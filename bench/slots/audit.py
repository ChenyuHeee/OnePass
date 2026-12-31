#!/usr/bin/env python3
"""Verify slot selection, injected faults, target output and all observed row differences."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import csv
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_sources import matches as matches_build_input

from instrument import stage

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"memory"))
from analyze import extract, fields, one, read_case, require, write_table
from detail import examine, tiles_from
from effects import load
from host import digest, signature
from persist import identity

MODES = dict(left=(603,0),right=(0,603),alternate=(302,301),prefetch=(302,301))
ORDERS = ["left right prefetch alternate","right alternate left prefetch",
          "alternate prefetch right left","prefetch left alternate right"]
WIDTH = 16 * 1024
FAULTS = [(0,1512,20,38,2,3),(1,0,100,100,1,1),(14,0,2735,2735,1,8)]
DIFFERENCES = "file mode pos canonical stride tile slot offset first last changed bits rising".split()


def slot_for(mode,tile):
    return tile%2 if mode in ("alternate","prefetch") else int(mode=="right")


def head_rows(tile):
    # Partition by the start of the row. Tail tiles and the two strides differ.
    return min(tile["rows"],(WIDTH-1)//(tile["bytes"]//tile["rows"])+1)


def exposure(tiles,mode,n,rows):
    """Per-slot denominators for one prefill and two decode passes per process."""
    result = []
    for slot,count in enumerate(MODES[mode]):
        selected = [t for t in tiles if slot_for(mode,t["tile"])==slot]
        require(len(selected)==count,"slot exposure")
        if not count:
            continue
        head = sum(map(head_rows,selected))
        tail = sum(t["rows"] for t in selected)-head
        for phase,steps in (("prefill",n),("decode",2*n)):
            for region,total in (("head",head),("tail",tail)):
                sample = [r for r in rows if r["slot"]==slot and (r["pos"]==0)==(phase=="prefill")
                          and (r["offset"]<WIDTH)==(region=="head")]
                visits = total*steps
                require(len(sample)<=visits,"too many recovery events")
                result.append(dict(mode=mode,slot=slot,phase=phase,region=region,steps=steps,
                                   visits=visits,suspect=len(sample),
                                   per_million=round(len(sample)*1e6/visits,6),
                                   distinct_canonical=len({r["canonical"] for r in sample})))
    require(sum(r["suspect"] for r in result)==len(rows),"lost recovery events")
    require(sum(r["visits"] for r in result)==3*n*sum(t["rows"] for t in tiles),"slot coverage")
    return result


def hashes(path):
    return re.findall(r"^([0-9a-f]{64})  (.+)$",path.read_text(),re.M)


def validate(log, mode, reference, tiles):
    tag = "B2" if mode=="prefetch" else "B1"
    case = one(log,"case")
    require(case["variant"]==mode and case["tag"]==tag,"wrong slot case")
    require(one(log,"exit")["rc"]=="0" and signature(log)==reference,"incomplete or different scores")
    require(one(log,"plan")["policy"]==tag and one(log,"done")["generated"]=="3","policy or count")
    require(one(log,"ready")["prefetch"]==("double-buffer" if tag=="B2" else "synchronous"),"reader")
    require(len(extract(log,"slots"))==3 and len(extract(log,"traffic"))==3,"forward count")
    left,right = MODES[mode]
    for stat in extract(log,"slots"):
        require(stat==dict(mode=mode,left=str(left),right=str(right),bytes="1048576"),"slot counts")
    sizes = {t["tile"]:t["bytes"]//t["rows"] for t in tiles}
    rows,pending,source = [],[],None
    positions = []
    for line in log.splitlines():
        if line.startswith("retry_row "):
            require(source is None,"missing row comparison")
            source = fields(line)
        elif line.startswith("difference "):
            require(source is not None,"missing original row")
            d = {k:int(v) for k,v in fields(line).items()}
            t = d["tile"]
            require(0<=t<len(tiles),"tile range")
            slot = slot_for(mode,t)
            require(d["slot"]==slot and source["from"]=="read","difference slot")
            size = sizes[t]
            require(0<=d["offset"]<tiles[t]["bytes"] and d["offset"]%size==0 and
                    tiles[t]["offset"]+d["offset"]==int(source["canonical"])==int(source["physical"]),
                    "invalid row offset")
            require(0<=d["first"]<=d["last"]<size and 1<=d["changed"]<=d["last"]-d["first"]+1 and
                    d["changed"]<=d["bits"]<=8*d["changed"] and 0<=d["rising"]<=d["bits"],
                    "inconsistent difference")
            pending.append(dict(canonical=int(source["canonical"]),stride=size,**d))
            source = None
        elif line.startswith(("prefill ","decode ")):
            phase = fields(line)
            pos = int(phase["pos"])
            positions.append(pos)
            require(source is None and len(pending)<=int(phase["retries"]),"missing differences")
            rows.extend(dict(pos=pos,**r) for r in pending)
            pending = []
    require(positions==[0,2,3] and not pending and source is None,"phase order")
    return rows


def calibration(root,tiles,reference):
    raw = root/"slots"/"validation"
    files = {f:d for d,f in hashes(raw/"build.txt")}
    with TemporaryDirectory() as name:
        src = Path(name)/"staged"
        stage(src)
        for path in src.iterdir():
            require(digest(path)==files[path.name],"changed generated code "+path.name)
    for script in ["board.sh","linux.sh","instrument.py","build.sh"]:
        require(matches_build_input(HERE/script, files["/scripts/"+script]),"changed diagnostic script")
    inputs = [d for d,f in hashes(root/"host"/"inputs.sha256")]
    require([files["/in/model."+s] for s in ("a7q4c","a7q4c.sums","a7q4")]==inputs[1:],"model")
    outputs = {f:d for d,f in hashes(raw/"outputs.sha256")}
    require(len(outputs)==8,"missing calibration")
    for mode in MODES:
        for test in ["fault","rv32"]:
            path = raw/f"{test}-{mode}.txt"
            require(digest(path)==outputs["/logs/"+path.name],"calibration log")
            log = path.read_text()
            rows = validate(log,mode,reference,tiles)
            observed = [tuple(r[k] for k in ("tile","offset","first","last","changed","bits")) for r in rows]
            fault = test=="fault"
            require(observed==(FAULTS*3 if fault else []),"fault injection result")
            for step in extract(log,"prefill")+extract(log,"decode"):
                require((int(step["retries"]),int(step["fallback_rows"]))==
                        ((6,3) if fault else (0,0)),"wrong retry count")
    print("Verified diagnostic sources, 4 injected-fault tests and 4 RV32 QEMU runs")
    return files["/binout/slot-probe"]


def core_offsets(root,tiles):
    # Count row starts, not bytes. The last short tile of each tensor is included.
    head = sum(map(head_rows,tiles))
    total = sum(t["rows"] for t in tiles)
    errors = load(root/"recoveries.csv")
    result = []
    for tag in ("B0","B1","B2"):
        for phase in ("prefill","decode"):
            events = [e for e in errors if e["tag"]==tag and (int(e["pos"])==0)==(phase=="prefill")]
            steps = sum(r["tag"]==tag and r["phase"]==phase for r in load(root/"phases.csv"))
            starts = [int(e["canonical"])-tiles[int(e["tile"])]["offset"] for e in events]
            result.append(dict(tag=tag,phase=phase,steps=steps,rows=steps*total,
                head_rows=steps*head,events=len(starts),head_events=sum(x<WIDTH for x in starts)))
    return result


def board_run(path,mode,root,tiles,reference):
    log = path.read_text()
    row = read_case(path)[0]
    _,errors,_ = examine(path,tiles,root/"host")
    observed = validate(log,mode,reference,tiles)
    require([(int(e["pos"]),int(e["canonical"])) for e in errors]==
            [(d["pos"],d["canonical"]) for d in observed],"recovery order")
    require(one(log,"plan")["estimate"]=="8593696","buffer allocation")
    return dict(file=path.name,mode=mode,epoch=row["epoch"],
                first_s=row["first_s"],decode_s=row["decode_s"],total_s=row["total_s"],
                peak_rss_mib=row["peak_rss_mib"],mmc_mib=row["mmc_mib"],
                suspect=len(observed),decode_suspect=sum(d["pos"]>0 for d in observed),
                head_suspect=sum(d["offset"]<WIDTH for d in observed),
                one_bit=sum(d["bits"]==1 for d in observed),
                one_byte=sum(d["changed"]==1 for d in observed),
                bits=sum(d["bits"] for d in observed),rising=sum(d["rising"] for d in observed),
                retries=row["retries"],fallback=row["fallback_rows"],oom=row["oom"]),observed


def board(root,out,tiles,reference,runner):
    raw = root/"slots"/"board"
    require((raw/"slots.rc").read_text().strip()=="0","slot job failed")
    console = raw/"slots.console"
    recorded = hashes(console)
    expected = [f"slots-p{i}-{mode}.txt" for i,order in enumerate(ORDERS,1) for mode in order.split()]
    require([f for _,f in recorded if f.endswith(".txt")]==expected,"unbalanced trial order")
    driver = identity("slots.sh") if (root/"board"/"restart.console").is_file() else digest(HERE/"board.sh")
    for file,expected_hash in (("slots.sh",driver),("slot-probe",runner)):
        require([d for d,n in recorded if n==file]==[expected_hash]*4,"different diagnostic "+file)
    require({f.name for f in raw.glob("*.txt")}==set(expected),"unexpected probe logs")
    runs,rows,summary,rates = [],[],[],[]
    for checksum,file in recorded:
        if file not in expected:
            continue
        require(digest(raw/file)==checksum,file+" hash")
        mode = file[:-4].split("-")[-1]
        run,observed = board_run(raw/file,mode,root,tiles,reference)
        runs.append(run)
        rows.extend(dict(file=file,mode=mode,**r) for r in observed)
    for mode in MODES:
        items = [r for r in runs if r["mode"]==mode]
        rates.extend(exposure(tiles,mode,len(items),[r for r in rows if r["mode"]==mode]))
        item = dict(mode=mode,n=len(items))
        for k in ("first_s","decode_s","total_s","peak_rss_mib","mmc_mib"):
            item[k] = round(median(float(i[k]) for i in items),6)
        for k in ("suspect","decode_suspect","head_suspect","one_bit","one_byte",
                  "bits","rising","retries","fallback","oom"):
            item[k] = sum(int(i[k]) for i in items)
        summary.append(item)
    write_table(out/"runs.csv",runs)
    with (out/"differences.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,DIFFERENCES,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_table(out/"exposure.csv",rates)
    write_table(out/"summary.csv",summary)
    print(f"Verified {len(runs)} independent A7 slot runs, {len(rows)} recovered matrix rows")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--calibration-only",action="store_true")
    a = parser.parse_args()
    root = a.root
    tiles = tiles_from(root/"tiles.csv")
    reference = signature((root/"host"/"B1.txt").read_text())
    runner = calibration(root,tiles,reference)
    out = a.out or root/"slots"
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/"core-offsets.csv",core_offsets(root,tiles))
    if not a.calibration_only:
        board(root,out,tiles,reference,runner)


if __name__=="__main__":
    main()
