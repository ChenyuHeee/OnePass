"""Rebuild the article's editable, dependency-free vector figures."""
import re
from xml.etree import ElementTree

import plots
import systems
import typography


def build(*, large=False):
    out={}
    adjustable=(systems.hardware,plots.locality,plots.pressure,plots.datapath,plots.media,
                plots.board,systems.handoff,plots.integrated)
    for fn in (systems.hardware,plots.locality,plots.pressure,systems.passes,systems.system,
               plots.media,plots.datapath,systems.lanes,plots.board,plots.kernel,systems.twin,
               systems.kv,systems.handoff,plots.endpoint,plots.integrated):
        svg=fn(large=large) if fn in adjustable else fn()
        if large:
            svg=typography.typeset(fn.__name__,svg)
        root=ElementTree.fromstring(svg)
        assert not re.search(r"[\u3400-\u9fff]",svg), "Non-English figure: "+fn.__name__
        labels={e.attrib["id"] for e in root.iter() if "id" in e.attrib}
        assert set(re.findall(r"url\(#([^)]+)\)",svg))<=labels
        assert root.attrib["aria-labelledby"].split()[0] in labels
        assert len(root.findall(".//{*}text"))>8 and not root.findall(".//{*}image")
        out[fn.__name__+".svg"]=svg
    return out
