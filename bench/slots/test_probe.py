#!/usr/bin/env python3
"""Negative tests on disposable copies of the fault calibration log."""
import unittest

from audit import HERE, MODES, exposure, signature, tiles_from, validate


class SlotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = HERE.parents[1]/"results"/"20261226"
        cls.tiles = tiles_from(root/"tiles.csv")
        cls.log = (root/"slots"/"validation"/"fault-alternate.txt").read_text()
        cls.reference = signature((root/"host"/"B1.txt").read_text())

    def test_probe(self):
        rows = validate(self.log,"alternate",self.reference,self.tiles)
        self.assertEqual([r["slot"] for r in rows],[0,1,0]*3)
        self.assertEqual(sum(r["bits"] for r in rows),36)
        rates = exposure(self.tiles,"alternate",1,rows)
        self.assertEqual([r["suspect"] for r in rates],[2,0,4,0,1,0,2,0])
        self.assertEqual(sum(r["distinct_canonical"] for r in rates),6)

    def test_exposure(self):
        for mode in MODES:
            rates = exposure(self.tiles,mode,4,[])
            self.assertEqual(sum(r["visits"] for r in rates),456064*12)
            self.assertEqual(sum(r["suspect"] for r in rates),0)
            # Independent enumeration, including short terminal tiles.
            head = sum(i*(t["bytes"]//t["rows"])<16384 for t in self.tiles for i in range(t["rows"]))
            self.assertEqual(sum(r["visits"] for r in rates if r["region"]=="head"),head*12)

    def test_bad_data(self):
        for before,after,reason in [
            ("left=302 right=301","left=301 right=302","slot counts"),
            ("tile=1 slot=1","tile=1 slot=0","difference slot"),
            ("offset=1512","offset=1513","row offset"),
            ("changed=2 bits=3","changed=2 bits=23","inconsistent difference"),
            ("TOKEN 264","TOKEN 265","scores"),
        ]:
            with self.subTest(field=before):
                self.assertIn(before,self.log)
                sample = self.log.replace(before,after,1)
                with self.assertRaisesRegex(ValueError,reason):
                    validate(sample,"alternate",self.reference,self.tiles)


if __name__=="__main__":
    unittest.main()
