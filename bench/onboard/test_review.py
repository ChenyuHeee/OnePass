"""Offline integrity tests. All deliberate changes occur only in temporary copies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
import csv
import io
import re
import shutil

import review as r

RAW = r.RECORD / "raw"
HISTORICAL = r.ROOT / "results/20261226/board/deep-h1-deep6.txt"


class ReviewTest(TestCase):
    def test_historical_profile(self):
        raw = HISTORICAL.read_text()
        run, phases, layers = r.profile(raw, "prior", "b6")
        self.assertEqual(str(run["first_s"]), "3640.284")
        self.assertEqual(str(run["decode_s"]), "112.129")
        self.assertEqual(str(run["body_s"]), "3588.7477")
        self.assertEqual(len(phases), 9)
        self.assertEqual(len(layers), 24)
        self.assertEqual(sum(x["prefill_s"] for x in layers), run["body_s"])
        self.assertEqual(phases[-1]["fallback_rows"], 1)
        self.assertEqual(run["mmc_sectors"], 154730638 - 151921426)

    def test_bad_clocks_and_counters(self):
        raw = HISTORICAL.read_text()
        for before, after in (("mmc_sectors=154730638", "mmc_sectors=1"),
                              ("layers_s pos=8", "layers_s pos=0"),
                              ("elapsed=112.129", "elapsed=112.150"),
                              ("kv_used=196608", "kv_used=196609"),
                              ("epoch=1798350942", "epoch=1798347188")):
            with self.subTest(key=before):
                self.assertIn(before, raw)
                with self.assertRaises(ValueError):
                    r.profile(raw.replace(before, after, 1), "prior", "b6")

    def test_control_without_board(self):
        ab, c = r.inputs(RAW)
        self.assertNotEqual(ab["new"], c["scalar"])
        with TemporaryDirectory() as temp:
            where = Path(temp)
            for name in ("host", "control"):
                shutil.copytree(RAW / name, where / name)
            self.assertEqual(r.summarize(where, preview=True), {})
            with self.assertRaises(FileNotFoundError):
                r.summarize(where)
            log = where / "control/build.txt"
            log.write_text(log.read_text().replace("-DONEPASS_SCALAR", "-DNOOP"))
            with self.assertRaises(ValueError):
                r.inputs(where)

    @skipUnless((RAW / "pair.sd").exists(), "first round not yet retrieved")
    def test_board_copies(self):
        with TemporaryDirectory() as temp:
            where = Path(temp) / "raw"
            shutil.copytree(RAW, where)
            r.summarize(where, preview=True)
            for name, regex, changed in (
                ("pair.rc", "^0", "1"),
                ("pair.console", "start new", "start b6"),
                ("pair.sd", r"[a-f0-9]{64}  pair-new.txt", "0" * 64 + "  pair-new.txt"),
                ("pair-new.txt", "TOKEN 13", "TOKEN 14"),
                ("pair-b6.txt", "logits=9ad1cd68", "logits=9ad1cd61"),
            ):
                with self.subTest(key=name):
                    path = where / name
                    saved = path.read_text()
                    mutation = re.sub(regex, changed, saved, count=1)
                    self.assertNotEqual(mutation, saved)
                    path.write_text(mutation)
                    with self.assertRaises(ValueError):
                        r.summarize(where, preview=True)
                    path.write_text(saved)

    @skipUnless((RAW / "reverse.sd").exists(), "reverse round not yet retrieved")
    def test_experiment_unit(self):
        tables = r.summarize(RAW)
        def rows(name):
            return list(csv.DictReader(io.StringIO(tables[name + ".csv"])))
        self.assertEqual([x["run"] for x in rows("runs")],
                         ["pair-B", "pair-A", "control-C", "reverse-A", "reverse-B"])
        self.assertEqual(len(rows("layers")), 5 * 24)
        self.assertEqual(len(rows("phases")), 2 * 9 + 3 * 2)
        paired = [x for x in rows("effects") if x["metric"] == "first_s" and x["kind"] == "matched"]
        self.assertEqual(len(paired), 2)
        self.assertTrue(all("C" not in x["variant"] + x["baseline"] for x in paired))


if __name__ == "__main__":
    main()
