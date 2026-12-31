"""Check an interrupted A/B run without admitting it to the timing sample."""
import re
from unittest import TestCase, main

import review as r
from replay import fields, digest, control
from stage import hashes


class Interrupted(TestCase):
    def test_interrupted_reverse(self):
        path = r.RECORD / "interrupted/reverse-1798616590"
        tmp = path / "reverse-b6.txt"
        raw = tmp.read_text()
        console = path / "reverse.console"
        receipt = path / "reverse.sd"
        expected = r.pair.preview() | {tmp.name: digest(tmp)}
        self.assertEqual(hashes(console), expected)
        self.assertEqual(hashes(receipt), expected)
        archive, = re.findall(r"^archive=(a7bench\.[a-zA-Z0-9]{6}\.reverse\.onepass)$",console.read_text(),re.M)
        self.assertEqual(receipt.read_text().splitlines()[0], "archive=" + archive)
        self.assertEqual(re.findall(r"^start (\w+) (\d+)$", console.read_text(), re.M), [("b6","1798616590")])
        self.assertEqual(r.single(raw, "case")["program"], "b6")
        self.assertEqual(raw.splitlines()[1], "args " + r.pair.ARGS["b6"])
        self.assertEqual(r.single(raw, "plan")["policy"], "B6")
        self.assertEqual(r.single(raw, "exit")["rc"], "143")
        self.assertEqual((path / "reverse.rc").read_text().strip(), "143")
        self.assertNotIn("pair complete", console.read_text())
        self.assertFalse((path / "reverse-new.txt").exists())
        self.assertFalse(fields(raw, "done") or fields(raw, "decode"))
        self.assertEqual(control(raw), ([], []))
        self.assertEqual(list(r.layers(raw)), [0])
        self.assertEqual([(step["pos"],step["input"]) for step in fields(raw, "prefill")], [("0","8")])
        self.assertEqual(r.single(raw,"traffic")["kv_used"], "196608")
        with self.assertRaises(ValueError):
            r.check_archive("reverse", path)


class Restart(TestCase):
    """Reconcile host UTC, prior readback and the fresh board directory after power loss."""
    def test_environment(self):
        host = r.RECORD / "raw/host"
        resume = r.RECORD / "raw/resume"
        self.assertEqual((host/"programs.txt").read_bytes(), (resume/"programs.txt").read_bytes())
        def stable(folder):
            return [s for s in (folder/"environment.txt").read_text().splitlines()[:-1]
                    if not s.startswith("MemAvailable:")]
        self.assertEqual(stable(host),stable(resume))
        time = (resume/"clock.txt").read_text().splitlines()[0].split()
        local, board = [int(s.split("=")[1]) for s in time]
        self.assertTrue(0 <= board-local <= 2)
        old = r.RECORD / "interrupted/reverse-1798616590"
        self.assertGreater(local,int(r.single((old/"reverse-b6.txt").read_text(),"exit")["epoch"]))
        mount = (resume/"mount.txt").read_text().splitlines()
        self.assertIn("not properly unmounted",mount[0])
        self.assertTrue(mount[1].startswith("/dev/mmcblk0p1 /mnt/sd exfat rw,"))
        self.assertGreaterEqual(int(mount[2]),board)
        new = r.RECORD / "raw/reverse.sd"
        if new.is_file():
            raw = (new.parent/"reverse-b6.txt").read_text()
            self.assertGreater(int(r.single(raw,"case")["epoch"]),int(mount[2]))
            self.assertNotEqual(new.read_text().splitlines()[0],(old/new.name).read_text().splitlines()[0])

    def test_prior_card_copies(self):
        raw = r.RECORD/"raw"
        old = r.RECORD/"interrupted/reverse-1798616590"
        lanes = r.ROOT/"results/20261230-lanes/raw"
        storage = r.ROOT/"results/20261230-sd/raw"
        expected = b"".join(p.read_bytes() for p in (raw/"pair.sd",raw/"control.sd",lanes/"early.sd",
                             lanes/"late.sd",lanes/"pages.sd",storage/"storage.sd",old/"reverse.sd"))
        self.assertEqual((raw/"resume/prior-archives.txt").read_bytes(),expected)


if __name__ == "__main__":
    main()
