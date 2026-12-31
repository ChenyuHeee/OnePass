"""Recover the plotted observations from checked A7 logs without network access."""
from functools import lru_cache
import csv
import io
import sys

from vector import ROOT, RES

sys.path.insert(0,str(ROOT/"bench/lanes"))
import verify as lanes


def parse(s):
    return list(csv.DictReader(io.StringIO(s)))


def captured(group, label):
    """Only use a closed run if host, driver and SD readback still agree."""
    base=RES/("20261230-"+group)/"raw"
    receipt=base/(label+".sd")
    if not receipt.is_file():
        return False
    archive,files=lanes.r.check_archive(label,base)
    console=base/(label+".console")
    digests=lanes.r.hashes(receipt)
    lanes.r.check(receipt.read_text().splitlines()[0]=="archive="+archive and
                  digests==lanes.r.hashes(console) and
                  all(digests.get(name)==lanes.r.digest(base/name) for name in files),
                  "unverified process logs for "+label)
    return True


@lru_cache
def traces():
    path=lanes.DATA/"raw"
    other=lanes.r.RECORD/"raw"
    # Check both the prompt and score hashes, the SD receipts, order and counters.
    tables=lanes.board(path,other,*lanes.offline(path/"validation"),partial=True)
    base=lanes.r.summarize(other,preview=True)
    all_runs=parse(tables["story.csv"])
    layers=parse(base["layers.csv"])+parse(tables["layers.csv"])
    out=[]
    for row in all_runs:
        points=[e for e in layers if e["run"]==row["run"]]
        assert [int(e["layer"]) for e in points]==list(range(1,25))
        out.append(dict(**row,series=[float(e["prefill_s"]) for e in points]))
    return out


def endpoints():
    runs={s["run"]:s for s in traces()}
    return runs["pair-A"],runs["early-E"],"B6 (first-fill)","Interleaved prefill"
