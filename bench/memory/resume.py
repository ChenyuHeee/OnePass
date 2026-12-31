#!/usr/bin/env python3
"""Read and validate the two A7 sessions around the interrupted long input sweep."""
from argparse import ArgumentParser
from pathlib import Path
import os
import re

from analyze import one, read_case, require
from checkpoint import check_fragments, DEEP
from detail import examine, tiles_from
from host import digest
from persist import NAMES, identity

RECOVERED = "deep-h2-deep4.txt"
OLD = (*DEEP,RECOVERED)
NEW = ("deep-h3-deep4.txt","deep-h3-deep6.txt")


def read_hashes(path):
    lines = path.read_text().splitlines()
    pairs = [re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9._-]+)",line) for line in lines]
    require(all(pairs),"invalid SHA-256 line in "+str(path))
    items = {m[2]:m[1] for m in pairs}
    require(len(items)==len(pairs),"duplicate SD file name")
    return items


def build_id(root):
    text = (root/"quality"/"raw"/"cross.txt").read_text()
    runner, = re.findall(r"^([0-9a-f]{64})  /out/a7-qwen$",text,re.M)
    return runner


def expected_sd(raw,runner):
    entries = {k:identity(k) for k in NAMES}
    entries["runner"] = runner
    for suite in ("restart","extra","matched","sustain"):
        for f in [raw/(suite+".console"),raw/(suite+".rc"),*raw.glob(suite+"-*.txt")]:
            entries[f.name] = digest(f)
    entries.update({name:digest(raw/name) for name in OLD})
    require(len(entries)==63,"previous SD archive file count")
    return entries


def old_session(raw):
    """The pre-reboot script never recorded an overall exit, only per-process exits."""
    runner = build_id(raw.parent)
    prior = raw.parent/"checkpoint"/"raw"
    console = check_fragments(prior,runner)
    old_archive = (raw/"restart.console").read_text().splitlines()
    new_archive = (raw/"resume"/"restart.console").read_text().splitlines()
    require((raw/"resume"/"restart.rc").read_text().strip()=="0" and
            re.fullmatch(r"archive=a7bench\.[a-zA-Z0-9]{6}\.records",new_archive[0]) and
            old_archive[0]!=new_archive[0],"independent SD backup")
    require(old_archive[1:4]==new_archive[1:4] and old_archive[5:]==new_archive[5:] and
            re.fullmatch(r"session=restart epoch=\d+",new_archive[4]),"restart configuration changed")
    stage = {k:identity(k) for k in NAMES}
    stage["runner"] = runner
    require(read_hashes(raw/"resume"/"stage.sha256")==stage,"staged binary or script mismatch")
    previous = read_hashes(raw/"resume"/"readback-1.sha256")
    require(previous==expected_sd(raw,runner),"SD readback mismatch")
    entries = re.findall(r"^([0-9a-f]{64})  (\S+\.txt)$",console,re.M)
    require(entries==[(previous[f],f) for f in DEEP],"SD vs pre-reboot UART checksums")
    for sha,name in entries:
        tail = (raw/name).read_text().splitlines()[-2:]
        require("\n".join(tail+[sha+"  "+name]) in console,"exit vs original console "+name)
    recovered = (raw/RECOVERED).read_bytes()
    for end in (32,48,56):
        fragment = (prior/f"deep-h2-deep4-{end}.partial").read_bytes()
        require(recovered.startswith(fragment),f"recovered run does not match {end}-position snapshot")
    last = 0
    for name in OLD:
        text = (raw/name).read_text()
        start = int(one(text,"case")["epoch"])
        end = one(text,"exit")
        require(start>=last and end["rc"]=="0" and int(end["epoch"])>start,"previous process exit/order")
        last = int(end["epoch"])
    require(int(new_archive[4].split("=")[-1])>last,"session time ordering")
    return [(previous[f],f) for f in OLD]


def resumed_deep(raw):
    before = old_session(raw)
    active = raw/"resume"
    require((active/"deep.rc").read_text().strip()=="0","h3 driver exit")
    text = (active/"deep.console").read_text()
    require(re.findall(r"^(begin|end) (\S+) \d+$",text,re.M)==[("begin","deep-h3"),("end","deep-h3")],
            "missing or duplicate h3 marker")
    require(re.findall(r"^start (\S+) \d+$",text,re.M)==["deep4","deep6"],"h3 execution order")
    require(re.findall(r"^([a-f0-9]{64})  runner$",text,re.M)==[build_id(raw.parent)] and
            re.findall(r"^([a-f0-9]{64})  deep.sh$",text,re.M)==[identity("deep.sh")],"h3 runner or driver")
    after = re.findall(r"^([0-9a-f]{64})  (\S+\.txt)$",text,re.M)
    require([f for _,f in after]==list(NEW),"h3 raw log coverage")
    for sha,name in after:
        saved = (raw/name).read_text().splitlines()
        require("\n".join(saved[-2:]+[sha+"  "+name]) in text,"h3 footer "+name)
    return before+after


def capture(root,output,port):
    # Optional recovery only. No file is created, removed or executed on the board.
    from uart import Console
    archive = (root/"board"/"restart.console").read_text().splitlines()[0].split("=",1)[1]
    require(re.fullmatch(r"a7bench\.[a-zA-Z0-9]{6}\.records",archive),"invalid archive name")
    output.mkdir(parents=True,exist_ok=False)
    with Console(port,0.018) as c:
        c.cmd("a7_prev=$(pwd); cd /mnt/sd/workspace/qwen-a7/"+archive)
        try:
            c.fetch(RECOVERED,output/RECOVERED)
            target = output/"readback-1.sha256"
            target.write_text(c.cmd("sha256sum *",115)+"\n")
            files = read_hashes(target)
            require(digest(output/RECOVERED)==files[RECOVERED],"recovered file checksum")
        finally:
            c.cmd('cd "$a7_prev"')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--read-sd",type=Path,help="optional new local directory for a read-only UART capture")
    parser.add_argument("--port",default=os.environ.get("A7_UART"))
    a = parser.parse_args()
    if a.read_sd:
        require(a.port,"specify --port or A7_UART")
        capture(a.root,a.read_sd,a.port)
        return
    raw = a.root/"board"
    old_session(raw)
    tiles = tiles_from(a.root/"tiles.csv")
    for file in OLD:
        row,_ = read_case(raw/file)
        require(file.endswith("-"+row["tag"]+".txt"),"inconsistent role")
        examine(raw/file,tiles,a.root/"host")
    print("Verified 63 prior SD files, 3 matching B4 prefix snapshots, 4 complete h1/h2 runs and the new system snapshot")


if __name__=="__main__":
    main()
