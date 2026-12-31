"""Test attribution using board time for runs, device counters for phase boundaries."""
from unittest import TestCase, main

import observations as o


class ObservationsTest(TestCase):
    def test_boundaries(self):
        sequence = [{"mmc_sectors":str(x)} for x in (10,25,40)]
        self.assertIs(o.phase_of(sequence,26),sequence[2])
        for x in (0,10,25,40,41):
            with self.assertRaises(ValueError):
                o.phase_of(sequence,x)

    def test_exposures(self):
        readings = o.samples(o.RAW)
        jobs, events, steps = o.audit(readings)
        counts = {p["log"]:p for p in jobs}
        self.assertEqual(counts["reverse-new"]["device_samples"],"unknown prefill-0")
        self.assertEqual(counts["initial-b6"]["saved_queries"],5)
        self.assertEqual(counts["combined-twin"]["saved_queries"],2)
        if "cut-new" in counts:
            self.assertEqual(counts["cut-new"]["device_samples"]," ".join(["prefill-0"]*4))
        if "longer-lanes" in counts:
            self.assertEqual(counts["longer-lanes"]["saved_queries"],0)
            raw = o.RESULTS/"20261230-lanes/raw"
            self.assertRegex((raw/"longer.passive").read_text(),
                             r"^driver=longer rc=0 host_received_epoch=[0-9]+\n$")
            self.assertEqual((raw/"longer.rc").read_text(),"0\n")
        self.assertEqual(len(events),7)
        self.assertEqual([(r["pos"],r["samples"],r["pswpout_delta"]) for r in steps if r["pswpout_delta"]],
                         [("4",1,1),("52",0,10)])
        self.assertTrue(all(s["vm_swap_kib"]=="0" for s in steps))


if __name__=="__main__":
    main()
