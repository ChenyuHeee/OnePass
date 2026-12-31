"""Check the 24-layer export with the saved traces, without mixing emulator and A7 data."""
from decimal import Decimal as D
from unittest import TestCase, main, skipUnless
import csv
import io
import re

import verify as v

RAW = v.DATA / "raw"


class TimelineTest(TestCase):
    def test_shape_and_phase_totals(self):
        ref = (RAW / "rv32/new.txt").read_text()
        layers = v.r.layers(ref)
        out = v.layer_table(layers)
        self.assertEqual([s["layer"] for s in out],list(range(1,25)))
        for phase, p in zip(("prefill_s","decode1_s","decode2_s"), (0,241,242),strict=True):
            self.assertEqual([s[phase] for s in out],layers[p])
        with self.assertRaises(ValueError):
            v.layer_table({k:layers[k] for k in (0,242,241)})
        layers[0].pop()
        with self.assertRaises(ValueError):
            v.layer_table(layers)

    @skipUnless((RAW / "cut.sd").is_file(), "awaiting complete board receipt")
    def test_board_phases_and_progress(self):
        ref = v.verify_reference(RAW / "rv32")
        data = v.verify_board(RAW, ref)
        rows = list(csv.DictReader(io.StringIO(data["layers.csv"])))
        phases = list(csv.DictReader(io.StringIO(data["phases.csv"])))
        self.assertEqual(len(rows),24)
        for name,phase in zip(("prefill_s","decode1_s","decode2_s"),phases,strict=True):
            self.assertEqual(sum(D(s[name]) for s in rows),D(phase["body_s"]))
        raw = (RAW / "cut-new.txt").read_text()
        bad = re.sub(r"(^progress [^\n]+?elapsed=)[0-9.]+",r"\g<1>0.00",raw,count=1,flags=re.M)
        self.assertNotEqual(raw,bad)
        with self.assertRaisesRegex(ValueError,"progress outside"):
            v.verify_timeline(bad,ref,"new")


if __name__=="__main__":
    main()
