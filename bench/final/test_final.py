"""Reject attribution errors using temporary copies and the stored RV32 reference."""
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
import csv
import io
import shutil

import verify as v

RAW = v.DATA / "raw"
QEMU = RAW / "rv32"


class MatchedTest(TestCase):
    def test_expected_load_and_occupancy(self):
        sha, records = v.offline(QEMU)
        self.assertEqual(len(sha), 64)
        self.assertEqual(sum(x["mapped_bytes"] for x in records[:-1]), 3297014784)
        self.assertEqual(records[-1]["mapped_bytes"], 277853184)
        self.assertEqual(records[-1]["kv_used"], 65*24*1024)
        self.assertEqual([x["pos"] for x in records if x["head_bytes"]], [60, 64])

    def test_mismatched_reference(self):
        text = (QEMU / "initial.txt").read_text()
        for old, new in (("--batch 4", "--batch 8"), ("B0 fill", "B1 fill"),
                         ("pos=20 input=4", "pos=21 input=4"), ("prefill pos=24", "missing pos=24"),
                         ("layers_s pos=48", "layers_s pos=47"), ("kv_used=98304", "kv_used=32768"),
                         ("mapped_bytes=201277440", "mapped_bytes=0"), ("read_bytes=0", "read_bytes=1"),
                         ("TOKEN 13 top", "TOKEN 14 top"), ("3197:15.5448", "3197:15.5449"),
                         ("logits=9ad1cd68d7455072", "logits=9ad1cd68d7455073"), ("exit rc=0", "exit rc=1")):
            with self.subTest(key=old):
                self.assertIn(old, text)
                with self.assertRaises(ValueError):
                    v.mapped(text.replace(old, new, 1), True)

    def test_ambiguous_file(self):
        with TemporaryDirectory() as path:
            folder = Path(path) / "rv32"
            shutil.copytree(QEMU, folder)
            file = folder / "inputs.txt"
            text = file.read_text()
            file.write_text(text + text.splitlines()[-1] + "\n")
            with self.assertRaises(ValueError):
                v.offline(folder)
            file.write_text(text.replace("model.a7q4c.sums", "bad"))
            with self.assertRaises(ValueError):
                v.offline(folder)

    def test_percentage_and_reciprocal(self):
        ref = dict.fromkeys(("first_s", "total_s", "decode_s", "body_s", "matrix_bytes",
                             "mmc_mib", "peak_rss_mib"), D(100))
        opt = ref | {"total_s": 80, "decode_s": 125, "mmc_mib": 25}
        rows = {x["metric"]: x for x in v.effects(ref, opt)}
        self.assertEqual(D(rows["total_s"]["reduction_pct"]), 20)
        self.assertEqual(D(rows["total_s"]["rate_gain_pct"]), 25)
        self.assertEqual(D(rows["decode_s"]["change_pct"]), 25)
        self.assertEqual(D(rows["mmc_mib"]["rate_gain_pct"]), 300)
        self.assertEqual(rows["matrix_bytes"]["rate_gain_pct"], "")
        with self.assertRaises(ValueError):
            v.effects(ref, opt | {"mmc_mib": 0})

    @skipUnless((RAW / "initial.sd").exists(), "B0 pending")
    def test_card_copy(self):
        with TemporaryDirectory() as path:
            folder = Path(path) / "raw"
            shutil.copytree(RAW, folder)
            sha, reference = v.offline(QEMU)
            text = v.captured(folder, "initial", sha)
            self.assertEqual(v.mapped(text), reference)
            (folder / "initial-b6.txt").write_text(text + "\n")
            with self.assertRaises(ValueError):
                v.captured(folder, "initial", sha)

    @skipUnless((RAW / "initial.sd").exists(), "B0 pending")
    def test_memory_boundaries(self):
        text = (RAW / "initial-b6.txt").read_text()
        run, phases, _ = v.measured(text, "initial-B0", "b0", "mmap", "byte")
        rows = v.memory_steps(text, run, phases)
        self.assertEqual(len(rows), 18)
        self.assertEqual(sum(x["delta_pswpout"] for x in rows), run["pswpout"])
        self.assertEqual(max(x["RssFile_kib"] for x in rows), run["sampled_max_file_kib"])
        with self.assertRaises(ValueError):
            v.memory_steps(text, run, phases[1:])
        with self.assertRaises(ValueError):
            v.memory_steps(text, run | {"init_sectors": run["init_sectors"]+1}, phases)

    @skipUnless((RAW / "single.sd").exists() or (v.t.DATA / "raw/combined.sd").exists(), "endpoint pending")
    def test_request_rollups(self):
        tables = v.analyze(RAW)
        rows = list(csv.DictReader(io.StringIO(tables["requests.csv"])))
        self.assertEqual(rows[0]["run"], "initial-B0")
        self.assertIn(rows[1]["run"], ("single-H", "combined-I"))
        self.assertEqual(len(list(csv.DictReader(io.StringIO(tables["phases.csv"])))), 19)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(tables["layers.csv"])))), 48)
        snap = list(csv.DictReader(io.StringIO(tables["memory.csv"])))
        self.assertEqual(len(snap), 21)
        for run in rows:
            points = [s for s in snap if s["run"] == run["run"]]
            self.assertEqual([points[0]["phase"], points[-1]["phase"]], ["ready", "decode"])
            for k in ("mmc_reads", "mmc_sectors", "pgmajfault", "workingset_refault_file"):
                self.assertEqual(sum(int(s["delta_"+k]) for s in points), int(run[k]))
        self.assertEqual(tuple(int(x["matrix_bytes"]) for x in rows), (3574867968, 490182336))


if __name__ == "__main__":
    main()
