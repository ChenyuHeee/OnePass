"""Fast regressions on the saved data. No measurement or fabricated board log is written."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock
import shutil

import pair
import recovery
import replay
from bounds import DATA, BASE


class RecordTest(TestCase):
    def test_placement(self):
        a=replay.account(239,2)[0]
        b=replay.account(240,2)[0]
        self.assertEqual((a["head"],b["head"]),(0,524160))
        self.assertEqual(replay.account(512,16)[0]["body"],replay.account(512,513)[0]["body"])
        self.assertEqual(replay.account(1024,1)[0]["planned"],277853184)
        with self.assertRaises(ValueError):
            replay.account(1024,2)

    def test_old_and_new_platforms(self):
        host=replay.control((BASE/"story-a7-qwen-onepass.txt").read_text())
        guest=replay.control((DATA/"rv32/story.txt").read_text())
        self.assertEqual([x.split()[1] for x in host[0]],[x.split()[1] for x in guest[0]])
        self.assertNotEqual(host[1],guest[1])
        self.assertEqual(guest,replay.control(pair.OLD.read_text()))

    def test_mutation(self):
        with TemporaryDirectory() as tmp:
            where=Path(tmp)
            for name in replay.NAMES:
                f="story-"+name+".txt"
                shutil.copyfile(BASE/f,where/f)
            new=where/"story-a7-qwen-onepass.txt"
            saved=new.read_text()
            for before,after in [("exit rc=0","exit rc=1"),("input=64","input=63"),
                                 ("read_bytes=277853184","read_bytes=277853180"),
                                 ("logits=","logits=0"),("TOKEN 13","TOKEN 14")]:
                with self.subTest(change=before):
                    new.write_text(saved.replace(before,after,1))
                    with self.assertRaises(ValueError):
                        replay.compare(where,"story")

    def test_boundary(self):
        damaged=(DATA/"recovery/repaired.txt").read_text()
        offsets=recovery.locations()
        recovery.verify_steps(damaged,recovery.CLEAN,*offsets)
        hot,streamed=map(str,offsets[2:])
        with self.assertRaises(ValueError):
            recovery.verify_steps(damaged.replace(streamed,hot),recovery.CLEAN,*offsets)

    def test_preview(self):
        self.assertEqual(set(pair.preview()),{"b6","new","board.sh"})

    def test_parser_only(self):
        # Exercise the parser with in-memory fixture fields. These snapshots are
        # emulated; actual device sectors and return time are deliberately absent.
        raw=(DATA/"rv32/story.txt").read_text()
        rest=raw.split("\n",1)[1].removesuffix("exit rc=0\n")
        record=("case program=new epoch=0 swappiness=60 readahead_kib=128\nargs "+pair.ARGS["new"]
                +"\n"+rest+"exit rc=0 epoch=1\n")
        file=Mock()
        file.read_text.return_value=record
        with self.assertRaises((KeyError,ValueError)):
            pair.read_log(file,"new")
        test_input=record.replace("snapshot phase=","snapshot mmc_sectors=100 phase=")
        file.read_text.return_value=test_input
        self.assertEqual(pair.read_log(file,"new")["matrix_bytes"],490182336)
        for old,new in [("mmc_sectors=100","mmc_sectors=200"),("epoch=1\n",""),
                        ("TOKEN 13","TOKEN 17"),("--cold","--cold 1")]:
            file.read_text.return_value=test_input.replace(old,new,1)
            with self.assertRaises(ValueError):
                pair.read_log(file,"new")


if __name__=="__main__":
    main()
