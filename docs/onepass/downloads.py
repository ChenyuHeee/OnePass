"""Self-contained data downloads. Strip host paths and never include executables."""
from base64 import b64encode
from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from vector import RES

SD="20261230-sd/"
L="20261230-lanes/"
R="20261230-onepass/"
T="20261230-twin/"
G="20261230-sector/"
OP="onepass/"
KV="20261226/kv-index/"


def story_logs():
    for group,p in ((R,"pair-b6"),(R,"pair-new"),(L,"early-lanes"),(R,"control-scalar"),
                    (L,"late-lanes"),(R,"reverse-b6"),(R,"reverse-new")):
        if (RES/group/"raw"/(p.split("-")[0]+".sd")).is_file():
            yield group+"raw/"+p+".txt"


def tabular():
    # Only include rows backed by a returned board receipt. Never export binaries.
    out={"numerics":["20261226/numerics.csv","20261226/math-differences.csv"],
         "offsets":["20261226/slots/core-offsets.csv"],
         "flex-paths":["20261226/flexinfer/"+x+".csv" for x in ("traces","upstream","diagnostics")],
         "other-policies":["20261226/index.csv"],
         "kv-candidates":[KV+x+".csv" for x in ("plans","quality","budget")],
         "kv-precision":[KV+x+".csv" for x in ("split/summary","split/ranking","sensitivity","joint","holdout",
                                               "weights/distribution")]}
    # Figure 9 ships the original process logs. Table 3 gives the ready-to-plot rows.
    if (RES/L/"story.csv").is_file():
        out["prefill-runs"]=[L+"story.csv",L+"comparisons.csv",L+"prediction-error.csv"]
    def attach(label, group, receipt, *items):
        root="20261230-"+group+"/"
        if (RES/root/"raw"/(receipt+".sd")).is_file():
            out.setdefault(label,[]).extend(root+k for k in items if (RES/root/k).is_file())
    attach("prefill-runs","l1","cache","request.csv","phases.csv")
    attach("prefill-runs","sd","storage","phases.csv")
    attach("slot-locations","sd","storage","recovery.csv")
    attach("l1","l1","probe","raw/probe-dots.txt","probe.csv","geometry.csv","prediction-error.csv")
    attach("pairs","twin","micro","raw/micro-twin.txt","micro.csv","prediction.csv")
    attach("pairs","twin","combined","comparison.csv")
    attach("rowfit","row","rowfit","story.csv","phases.csv","comparisons.csv")
    out["long-story"]=[L+"extrapolation.csv"]
    out["duration"]=[L+"duration-"+x+".csv" for x in ("fit","forecast","error")]
    attach("long-story","handoff","cut","request.csv","phases.csv","layers.csv")
    attach("long-story","lanes","longer","long-request.csv","long-phases.csv","long-layers.csv","long-error.csv")
    for group in ("sector","word"):
        attach("decode-runs",group,group,"runs.csv","steps.csv","paired.csv","decision.txt",
               "device-delta.csv","prediction-error.csv")
    for group,receipt in (("word","word"),("final","initial")):
        attach("slot-locations",group,receipt,"slot-counts.csv","slot-focus.csv","slot-events.csv")
    if (RES/"20261230-final/requests.csv").is_file():
        attach("matched-b0","final","initial","requests.csv","effects.csv","memory.csv","layers.csv")
        attach("integrated","final","initial","requests.csv","phases.csv")
        out["matched-b0"].extend(R+name+".csv" for name in ("query-events","query-phases"))
        if (RES/R/"query-runs.csv").exists():
            out["decode-runs"].append(R+"query-runs.csv")
    else:
        attach("matched-b0","final","initial","raw/initial-b6.txt")
    return out


def inputs():
    return {
        **tabular(),
        "hardware":[SD+"raw/design.txt"],
        "locality":[SD+"raw/legacy/board-micro.txt",SD+"raw/legacy/board-memory.txt",
                    L+"raw/pages-pages.txt",L+"prediction.csv"],
        "pressure":[SD+"raw/pressure.csv",SD+"phy.csv",SD+"raw/rtl.txt"],
        "passes":[SD+"tensors.csv"],
        "system":[SD+"demand.csv",L+"raw/early-lanes.txt"],
        "media":[SD+"read.csv",SD+"raw/storage-path.txt",SD+"phy.csv"],
        "datapath":[G+a+".csv" for a in ("buffer","extents","slot-bound","forecast")],
        "lanes":[L+"loop.csv",L+"prediction.csv"],
        "board":[*story_logs(),L+"prediction.csv"],
        "kernel":[OP+v+"/counts.csv" for v in ("rv32","portable/rv32","packed","separate")],
        "twin":[T+"loop.csv",T+"instructions.csv",T+"request-model.csv",
                "20261230-word/raw/validation/counts.csv"],
        "kv":[KV+"layer-budget.csv",SD+"demand.csv"],
        "handoff":[OP+"examples.csv",OP+"coverage.csv"],
        "endpoint":[L+"story.csv",L+"comparisons.csv"],
        "policies":["20261226/medians.csv"],
        "flexinfer":["20261226/flexinfer/runs.csv","20261226/flexinfer/medians.csv"],
    }


def source_archive(key):
    data=BytesIO()
    with ZipFile(data,"w") as z:
        for name in inputs()[key]:
            src=RES/name
            assert src.suffix in (".txt",".csv") and RES in src.resolve().parents
            raw=src.read_bytes()
            assert raw and b"/Users/" not in raw and b"\0" not in raw
            info=ZipInfo("results/"+name,(2026,12,30,0,0,0))
            info.compress_type=ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o100644 << 16
            z.writestr(info,raw,compresslevel=9)
    return (f'<a download="a7-{key}-data.zip" '
            f'href="data:application/zip;base64,{b64encode(data.getvalue()).decode()}">Data</a>')
