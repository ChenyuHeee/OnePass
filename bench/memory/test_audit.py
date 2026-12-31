#!/usr/bin/env python3
"""Negative checks use temporary copies, never edit the data under test."""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analyze import read_case
from checkpoint import build as build_checkpoint, check_fragments, deep_runs, original
from detail import examine, tiles_from
from effects import contrasts, load, positions, prefix_pairs
from host import digest
from inventory import check_previous, coverage, entry, SUITE_SIZE, COUNTS, primary_only
from numerics import check_trace
from verify import environment, hashes, restart
from persist import NAMES, staged
from resume import OLD, RECOVERED, old_session

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"results"/"20261226"
RAW = ROOT/"board"


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tiles = tiles_from(ROOT/"tiles.csv")

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.temp = Path(scratch.name)

    def check(self,tag,pattern,repl,message,detailed=False):
        name = "core-r1-"+tag+".txt"
        sample = (RAW/name).read_text()
        text,n = re.subn(pattern,repl,sample,count=1,flags=re.M)
        self.assertTrue(n and text!=sample,"lost original test condition")
        path = self.temp/name
        path.write_text(text)
        with self.assertRaisesRegex(ValueError,message):
            if detailed:
                examine(path,self.tiles,ROOT/"host")
            else:
                read_case(path)

    def test_prompt(self):
        self.check("B0",r" 12522 5193$"," 12522 5194","prompt mismatch")

    def test_partial_failure(self):
        self.check("B1",r"^exit rc=0","exit rc=1","non-zero exit")

    def test_truncated(self):
        self.check("B3",r"^done .*$","","expected one done")

    def test_partial_logits(self):
        self.check("B3",r" logits=\w+","","missing logit checksums")

    def test_different_logits(self):
        self.check("B5",r" logits=\w+"," logits=0000000000000000","different host",True)

    def test_wrong_weight_bytes(self):
        self.check("B2",r" read_bytes=\d+"," read_bytes=1","matrix coverage")

    def test_wrong_kv_page(self):
        self.check("B6",r" kv_pool=\d+"," kv_pool=0","KV pages")

    def test_wrong_eviction(self):
        self.check("B6",r" evicted=0"," evicted=1","KV eviction mismatch")

    def test_separate_math_trace(self):
        folder = self.temp/"math"
        folder.mkdir()
        (folder/"rv32.txt").write_text("function calls=1\n"*5)
        path = self.temp/"calls.bin"
        raw = b"".join(struct.pack("<4I",i,i+1,0,i+2) for i in range(5))
        path.write_bytes(raw)
        for name in ("build.txt","darwin-build.txt"):
            (folder/name).write_text(digest(path)+"  calls.bin\n")
        for platform in ("linux","darwin"):
            (folder/(platform+".csv")).write_text("call,op,input,rv32\n5,4,05,06\n")
        check_trace(self.temp,path)
        path.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError,"trace length"):
            check_trace(self.temp,path)
        path.write_bytes(raw[:-1]+b"1")
        with self.assertRaisesRegex(ValueError,"trace digest"):
            check_trace(self.temp,path)
        path.write_bytes(raw)
        (folder/"linux.csv").write_text("call,op,input,rv32\n5,4,09,06\n")
        with self.assertRaisesRegex(ValueError,"linux call 5 differs"):
            check_trace(self.temp,path)

    def test_deep_eviction_and_target(self):
        source = ROOT/"deep-reference"/"ref-h1-deep6.txt"
        self.assertEqual(read_case(source,reference=True)[1][0],64)
        with self.assertRaisesRegex(ValueError,"target vs emulated"):
            read_case(source)
        sample = source.read_text()
        path = self.temp/"deep.txt"
        for old,new,reason in [("evicted=4","evicted=3","KV eviction mismatch"),
                               ("kv_pool=1671168","kv_pool=1597440","KV pages"),
                               (" 8177 31626"," 8177 31625","prompt mismatch")]:
            self.assertIn(old,sample)
            path.write_text(sample.replace(old,new,1))
            with self.assertRaisesRegex(ValueError,reason):
                read_case(path,reference=True)

    def test_checkpoint_scope(self):
        if not (ROOT/"checkpoint"/"index.csv").exists() or (RAW/"deep.rc").exists():
            self.skipTest("specific to the interrupted archive")
        archive = original(ROOT,self.temp/"old") if (RAW/"resume").is_dir() else ROOT
        build_checkpoint(archive,self.temp)
        index = load(self.temp/"index.csv")
        for status,count in (("closed",64),("pair",2),("unpaired",1)):
            self.assertEqual(sum(r["status"]==status for r in index),count)
        for key,expected in (("phases",424),("outputs",385),("fallback_rows",2),("oom",0)):
            self.assertEqual(sum(int(r[key]) for r in index),expected)
        self.assertTrue(all(r["n"]=="1" for r in load(self.temp/"h1-pair.csv")))
        self.assertEqual([r["file"] for r in index if r["status"]=="unpaired"],
                         ["board/deep-h2-deep6.txt"])

    def test_timelines(self):
        # Fixture checks only the join and interval rules. Timing logs are tested separately.
        cases = []
        for name,n in SUITE_SIZE.items():
            width = n//(4 if name in {"sustain","slots"} else 3)
            for i in range(n):
                t = 2*len(cases)
                cases.append(dict(suite=name,round=i//width,session=1 if t<42 else 2 if t<136 else 3,
                                  start_epoch=t,end_epoch=t+1,program="test",**dict.fromkeys(COUNTS,0)))
        self.assertEqual(len(coverage(cases)),6)
        self.assertEqual(len(coverage(cases[:70],primary=True)),5)
        for extra in (69,71,86):
            with self.assertRaisesRegex(ValueError,"expected 70"):
                coverage(cases[:extra],primary=True)
        with self.assertRaisesRegex(ValueError,"expected 70"):
            coverage(cases[:-1])
        cases[0]["end_epoch"]=3
        with self.assertRaisesRegex(ValueError,"concurrent"):
            coverage(cases)
        cases[0]["end_epoch"]=1
        cases[0]["session"],cases[-1]["session"]=3,1
        with self.assertRaisesRegex(ValueError,"pair spans"):
            coverage(cases)

    def test_scope(self):
        self.assertFalse(primary_only(self.temp))
        (self.temp/"board-scope.txt").write_text("main=70 slots=0 isolated_attention=0\n")
        (self.temp/"kv-index"/"kernel"/"validation").mkdir(parents=True)
        (self.temp/"slots"/"validation").mkdir(parents=True)
        (self.temp/"slots"/"core-offsets.csv").touch()
        self.assertTrue(primary_only(self.temp))
        (self.temp/"slots"/"board").mkdir()
        with self.assertRaisesRegex(ValueError,"diagnostic"):
            primary_only(self.temp)

    def test_previous_index(self):
        items = [entry(ROOT,ROOT/r["file"]) for r in load(ROOT/"checkpoint"/"index.csv")]
        check_previous(ROOT,items)
        with self.assertRaisesRegex(ValueError,"repeated measurements"):
            check_previous(ROOT,items+[items[0]])
        items[0]["first_s"]="0"
        with self.assertRaisesRegex(ValueError,"changed checkpoint"):
            check_previous(ROOT,items)

    def test_checkpoint_boundaries(self):
        fragments = ROOT/"checkpoint"/"raw"
        if not fragments.exists():
            self.skipTest("no interrupted checkpoint")
        raw = self.temp/"checkpoint"/"raw"
        shutil.copytree(fragments,raw)
        shutil.copyfile(ROOT/"tiles.csv",self.temp/"tiles.csv")
        runner = {f:d for d,f in hashes(ROOT/"quality"/"raw"/"cross.txt")}["/out/a7-qwen"]
        board = self.temp/"board"
        board.mkdir()
        for name in ("deep-h1-deep4.txt","deep-h1-deep6.txt","deep-h2-deep6.txt","deep-h2-deep4.txt"):
            (board/name).write_text("incomplete")
        with self.assertRaisesRegex(ValueError,"three completed"):
            deep_runs(self.temp,runner)
        (board/"deep-h2-deep4.txt").unlink()
        with self.assertRaisesRegex(ValueError,"console checksum"):
            deep_runs(self.temp,runner)
        fragment = raw/"deep-h2-deep4-48.partial"
        old = digest(fragment)
        fragment.write_bytes(b"X"+fragment.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError,"UART checkpoint checksum"):
            check_fragments(raw,runner)
        manifest = raw/"uart.sha256"
        manifest.write_text(manifest.read_text().replace(old,digest(fragment)))
        with self.assertRaisesRegex(ValueError,"fragment prefix"):
            check_fragments(raw,runner)

    def test_recovered_sd(self):
        if not (RAW/"resume").is_dir():
            self.skipTest("requires the original SD readback")
        raw = self.temp/"board"
        for folder in ("board","checkpoint/raw","quality/raw"):
            shutil.copytree(ROOT/folder,self.temp/folder)
        self.assertEqual([name for sha,name in old_session(raw)],list(OLD))
        original_data = (raw/RECOVERED).read_bytes()
        saved_hash = digest(raw/RECOVERED)
        (raw/RECOVERED).write_bytes(original_data.replace(b"elapsed=",b"xlesped=",1))
        with self.assertRaisesRegex(ValueError,"SD readback mismatch"):
            old_session(raw)
        inventory = raw/"resume"/"readback-1.sha256"
        inventory.write_text(inventory.read_text().replace(saved_hash,digest(raw/RECOVERED)))
        with self.assertRaisesRegex(ValueError,"32-position snapshot"):
            old_session(raw)
        (raw/RECOVERED).write_bytes(original_data)
        shutil.copyfile(RAW/"resume"/inventory.name,inventory)
        with inventory.open("a") as f:
            f.write(saved_hash+"  "+RECOVERED+"\n")
        with self.assertRaisesRegex(ValueError,"duplicate SD"):
            old_session(raw)
        shutil.copyfile(RAW/"resume"/inventory.name,inventory)
        env = raw/"resume"/"restart.console"
        env.write_text(env.read_text().replace("read_ahead_kib=128","read_ahead_kib=1024"))
        with self.assertRaisesRegex(ValueError,"restart configuration"):
            old_session(raw)

    def test_wrong_offset(self):
        self.check("B5",r" physical=\d+"," physical=1","recovery offset",True)

    def test_wrong_slot(self):
        self.check("B1",r" slot=-1"," slot=1","wrong recovery slot",True)

    def test_bad_placement(self):
        src = (ROOT/"tiles.csv").read_text()
        path = self.temp/"tiles.csv"
        path.write_text(src.replace(",4096,",",4097,",1))
        with self.assertRaisesRegex(ValueError,"packed resident region"):
            tiles_from(path)

    def test_snapshot(self):
        source, = RAW.glob("system*.console")
        runner = {f:d for d,f in hashes(ROOT/"quality"/"raw"/"cross.txt")}["/out/a7-qwen"]
        index = hashes(ROOT/"host"/"inputs.sha256")[2][0]
        environment(RAW,runner,index)
        restart(ROOT,runner,index)
        # A new run uses the original label. Both names must bind to the same script.
        sample = source.read_text().replace(source.stem,"system")
        path = self.temp/"system.console"
        path.with_suffix(".rc").write_text("0\n")
        path.write_text(sample)
        environment(self.temp,runner,index)
        for old,new,reason in [("sector_bytes=512","sector_bytes=4096","sector size"),
                               ("3649504 ","3649503 ","table size"),
                               ("  matched.sh","  unmatched.sh","board script"),
                               (index,"0"*64,"index mismatch")]:
            self.assertIn(old,sample)
            path.write_text(sample.replace(old,new,1))
            with self.assertRaisesRegex(ValueError,reason):
                environment(self.temp,runner,index)

    @unittest.skipUnless(shutil.which("sh") and shutil.which("sha256sum"),"requires sh and sha256sum")
    def test_persistence(self):
        # No SD or privileged system sync needed. Only local temporary directories are used.
        work = self.temp/"a7bench.XXXXXX"
        work.mkdir()
        copy = self.temp/(work.name+".records")
        copy.mkdir()
        for name in NAMES:
            (work/name).write_bytes(staged(name))
            subprocess.run(["sh","-n",name],cwd=work,check=True)
        sync = work/"sync"
        sync.write_text("#!/bin/sh\necho synced >> sync.txt\n")
        sync.chmod(0o700)
        env = dict(os.environ,A7_MODEL_DIR=str(self.temp),PATH=str(work)+os.pathsep+os.environ["PATH"])
        def run(*cmd):
            return subprocess.run(["sh",*cmd],cwd=work,env=env,text=True,capture_output=True)
        name = "trial.txt"
        (work/name).write_text("measured\n")
        self.assertEqual(run("save.sh","log",name).returncode,0)
        self.assertEqual((work/"sync.txt").read_text(),"synced\n")
        (work/name).write_text("unrelated\n")
        self.assertEqual(run("save.sh","log",name).returncode,43)
        self.assertEqual((copy/name).read_text(),"measured\n")
        self.assertNotEqual(run("save.sh","log","../trial.txt").returncode,0)
        shutil.copyfile(HERE/"sd-proof.sh",work/"sd-proof.sh")
        proof = run("sd-proof.sh")
        self.assertNotEqual(proof.returncode,0)
        self.assertIn("count=1 failed=1",proof.stdout)
        (work/name).write_text("measured\n")
        self.assertEqual(run("sd-proof.sh").returncode,0)

    def test_archive(self):
        if not (RAW/"core.console").exists():
            self.skipTest("core suite not yet closed")
        raw = self.temp/"raw"
        raw.mkdir()
        for path in RAW.glob("core*"):
            shutil.copyfile(path,raw/path.name)
        cmd = [sys.executable,str(HERE/"analyze.py"),str(raw),str(self.temp)]
        def verify(reason=None):
            proc = subprocess.run(cmd,text=True,capture_output=True)
            if reason:
                self.assertNotEqual(proc.returncode,0)
                self.assertIn(reason,proc.stderr)
            else:
                self.assertEqual(proc.returncode,0,proc.stderr)
        verify()
        file = raw/"core-r1-B0.txt"
        file.write_bytes(file.read_bytes()+b"\n")
        verify("raw checksum")
        (raw/"core.rc").write_text("1\n")
        verify("suite exit")

    def test_pairing(self):
        runs = [r for r in load(ROOT/"runs.csv") if r["file"].startswith("core-")]
        with self.assertRaisesRegex(ValueError,"incomplete round"):
            contrasts(runs[:-1])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            contrasts(runs+runs[:1])
        # Deliberately make a ratio of unpaired medians disagree with the paired effect.
        for r in runs:
            rd = int(r["file"].split("-")[1][1:])-1
            if r["tag"]=="B3":
                r["decode_s"] = [10,20,100][rd]
            if r["tag"]=="B4":
                r["decode_s"] = [11,16,95][rd]
        contrast, = [r for r in contrasts(list(reversed(runs))) if r["base"]=="B3"
                     and r["variant"]=="B4" and r["metric"]=="decode_s"]
        self.assertEqual((contrast["paired_pct"],contrast["lower"]),(-5,2))

    def test_positions(self):
        runs = [r for r in load(ROOT/"runs.csv") if r["tag"] in ("B4","B6")]
        phases = [r for r in load(ROOT/"phases.csv") if r["tag"] in ("B4","B6")]
        rows = positions(runs,phases)
        self.assertEqual([r["positions"] for r in rows],[2,3,4]*2)
        self.assertEqual([int(r["kv_reserved_bytes"]) for r in rows],[393216]*3+[98304]*3)
        with self.assertRaisesRegex(ValueError,"incomplete step"):
            positions(runs,phases[1:])
        phases[0]["cached_bytes"]="1"
        with self.assertRaisesRegex(ValueError,"different step cached_bytes"):
            positions(runs,phases)

    def test_generation_pairs(self):
        # Use deliberately shuffled keys and a tie to distinguish paired from pooled times.
        left = {"x1":[10,30],"x2":[20,40]}
        right = {"x2":[24,38],"x1":[10,26]}
        values = {"extra":{"chunk":left,"first":right,"long4":left,"long8":right,
                           "long6":left,"long6first":right}}
        one,two = prefix_pairs(values)[:2]
        self.assertEqual((one["delta_s"],one["lower"],one["tied"]),(2,0,1))
        self.assertEqual((two["delta_s"],two["lower"],two["tied"]),(-3,2,0))
        right["x2"].pop()
        with self.assertRaisesRegex(ValueError,"generation lengths"):
            prefix_pairs(values)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=RAW)
    RAW = p.parse_args().raw
    unittest.main(argv=[sys.argv[0]])
