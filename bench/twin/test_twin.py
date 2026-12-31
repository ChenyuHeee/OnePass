"""Check page counterexamples, alias tails, two-order decisions and denial of invalid evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import io
import unittest

import verify as v


class Twin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=v.DATA/"raw/validation"
        cls.data=v.shape.tables(cls.raw)
        cls.model=list(csv.DictReader(io.StringIO(cls.data["request-model.csv"])))

    def test_geometry(self):
        for p in v.shape.pages():
            data=p["w_first_data_offset"]
            stride=p["width"]//64*36
            indices={(data+r*stride+k)//4096 for r in range(p["rows"]) for k in range(32)}
            self.assertEqual(len(indices),p["weight_pages"])
            self.assertEqual(p["max_total"]>4,p["width"]==4864 and p["rows"]==3)
        for r in self.model:
            # One real row is repeated exactly once per odd tile.
            self.assertEqual((int(r["rows"])+int(r["singleton_tiles"]))*int(r["width"])//64*
                             (int(r["prompt"])//4),2*int(r["twin_groups"]))
            self.assertLess(int(r["twin_loop_instructions"]),int(r["single_loop_instructions"]))
        self.assertEqual(sum(int(r["singleton_tiles"]) for r in self.model[:2]),144)

    def test_measurement(self):
        log=(self.raw/"qemu-probe.txt").read_text()
        rows=v.probe(log)
        def trial(x,y):
            return [dict(r,seconds="10" if r["mode"]=="single" else (x if r["pass"]=="1" else y))
                    for r in rows]
        self.assertEqual([r["passed"] for r in v.savings(trial("9","9"),self.model)],[1,1])
        self.assertEqual([r["passed"] for r in v.savings(trial("10","9"),self.model)],[0,1])
        self.assertEqual([r["passed"] for r in v.savings(trial("9","11"),self.model)],[1,0])
        for before,after in (("equal=6144","equal=6143"),("pass=1","pass=2"),("mode=twin","mode=single")):
            with self.assertRaises(ValueError):
                v.probe(log.replace(before,after,1))

    def test_assembly(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"altered.asm"
            original=(self.raw/"twin.asm").read_text()
            for before,after in (("t6,0(a2)","t6,4(a2)"),("ra,140(a2)","ra,140(sp)"),
                                 ("s0,0(a4)","s0,4(a4)")):
                self.assertIn(before,original)
                p.write_text(original.replace(before,after,1))
                with self.assertRaises(ValueError):
                    v.shape.group(p,True)

    def test_story(self):
        text=(self.raw/"qemu-integrated.txt").read_text()
        v.signature(text,"word")
        v.g.validate(text,"direct",v.r.REFERENCE,64,2,offline=True)
        with self.assertRaises(ValueError):
            v.signature(text.replace("rows=2 lanes=4","rows=1 lanes=4"),"word")
        with self.assertRaises(ValueError):
            v.g.validate(text.replace("TOKEN 13 ","TOKEN 14 "), "direct", v.r.REFERENCE,64,2,offline=True)


if __name__=="__main__":
    unittest.main()
