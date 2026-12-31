"""Corrupt temporary copies and verify the page experiment rejects misleading controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
import shutil

import access
import verify

LOGS = verify.DATA / "raw/validation"


class AddressTest(TestCase):
    def test_working_set(self):
        model = access.address_sets(LOGS / "repeat.asm")
        self.assertEqual([x["model_next_refills"] for x in model], [0, 0, 160])
        self.assertEqual([x["l1_lines"] for x in model], [9, 9, 9])
        self.assertEqual(access.GROUPS, 89456640)
        self.assertEqual(access.GROUPS // access.TIMES, 1365)
        # Page offset is the only free coordinate. Every group is bounded
        # independently of the allocator's starting alignment.
        for pitch, expected in ((10640, {4}), (140, {1, 2})):
            occupied = {len({(offset+t*pitch)//4096 for t in range(4)}) for offset in range(4096)}
            self.assertEqual(occupied, expected)

    def test_extrapolation(self):
        rows = verify.predict(verify.page_loop((verify.DATA/"raw/pages-pages.txt").read_text()))
        self.assertEqual(verify.as_csv(rows), (verify.DATA/"prediction.csv").read_text())
        long = verify.extrapolate(rows)
        self.assertEqual(verify.as_csv(long), (verify.DATA/"extrapolation.csv").read_text())
        for r,l in zip(rows,long):
            self.assertEqual(l["predicted_difference_s"]*16, r["predicted_difference_s"]*60)
        short = verify.deviations(dict(first_s=5600,body_s=5500),dict(first_s=3000,body_s=2900),
                                  rows[0], "sign")
        self.assertEqual(str(short[0]["observed_minus_predicted_s"]), "148.683860")
        self.assertEqual(str(short[1]["predicted_E_s"]), "3048.683860")

    def test_different_inner_loop(self):
        text = (LOGS / "repeat.asm").read_text()
        with TemporaryDirectory() as tmp:
            code = Path(tmp) / "repeat.asm"
            for old, new in (("t4,4(a0)", "t4,5(a0)"), ("t6,0(a6)", "t6,0(a5)"),
                             ("mul\tt3,t6,t4", "sw\tt3,0(sp)")):
                with self.subTest(op=old):
                    self.assertIn(old, text)
                    code.write_text(text.replace(old, new, 1))
                    with self.assertRaises(ValueError):
                        access.loop(code)

    def test_mutated_inputs(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "records"
            shutil.copytree(LOGS, folder)
            verify.offline(folder)
            for name, before, after in (
                ("qemu-pages.txt", "sums=51455", "sums=51454"),
                ("qemu-pages.txt", "count=5", "count=3"),
                ("qemu-story.txt", "logits=9859", "logits=1859"),
                ("qemu-cut.txt", "head=524160", "head=0"),
                ("sanitize-tail.txt", "TOKEN 279", "TOKEN 278"),
                ("build.txt", "  onepass/dot4.S", "  onepass/other.S"),
            ):
                with self.subTest(tag=before):
                    path = folder / name
                    original = path.read_text()
                    self.assertIn(before, original)
                    path.write_text(original.replace(before, after, 1))
                    with self.assertRaises((ValueError, KeyError)):
                        verify.offline(folder)
                    path.write_text(original)


if __name__ == "__main__":
    main()
