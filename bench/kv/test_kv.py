#!/usr/bin/env python3
"""Small regression and negative checks without weights, network or a serial device."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
import unittest

from audit import groups, read_layer
from layers import tile_cache, load_tiles, check_run, rows
from layerprobe import ALL, MIDDLE, program
from microcheck import check_log
from weights import assign
from capture import ROOT
from loops import generate
from verify_kv import sanitized
import split
import splitcheck

ROOT_DATA=ROOT/"results"/"20261226"
HERE=ROOT_DATA/"kv-index"


class KVTests(unittest.TestCase):
    def test_split_identical_capacity(self):
        plans=dict(split.settings(HERE/"split/pilot"))
        tiles=load_tiles(ROOT_DATA)
        self.assertEqual(len(plans),8)
        self.assertEqual(tuple(x^y for x,y in zip(plans["low"],plans["high"])),(ALL,ALL))
        for n in (1,4,5,65,128,255,256,1020,1021,1024):
            hit=[]
            for name,mask in plans.items():
                widths,cache,stats=splitcheck.allocation(tiles,mask,n)
                self.assertTrue(all(x in (256,512) for pair in widths for x in pair))
                self.assertLessEqual(sum(cache)+stats["kv_pool"],64<<20)
                self.assertLessEqual(stats["kv_used"],stats["kv_pool"])
                if name not in ("all","control"):
                    self.assertEqual(stats["kv_used"],18432*n)
                    hit.append(stats)
            self.assertTrue(all(x==hit[0] for x in hit))

    def test_split_reject_wrong_mask_and_distribution(self):
        tiles=load_tiles(ROOT_DATA)
        text=(HERE/"split/pilot/register/K01-forced.txt").read_text()
        _,targets,native,_=split.inputs(HERE,"register")
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"changed.txt"
            for changed in (text.replace("000001 000000","000000 000001"),
                            text.replace("tv=0.","tv=1.",1),
                            text.replace("vocabulary count=151936","vocabulary count=151935"),
                            text.replace("step=8","step=3")):
                self.assertNotEqual(text,changed)
                src.write_text(changed)
                with self.assertRaises(ValueError):
                    splitcheck.verify_run(src,tiles,targets,native,(1,0),False,None,set())

    def test_sanitizer_reject_changed_inputs_and_incomplete_steps(self):
        # Use real log fragments without modifying the archived evidence.
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for item in ("layer-runs","decodes","raw","weights"):
                (folder/item).symlink_to(HERE/item,target_is_directory=True)
            dest=folder/"sanitizer"
            copytree(HERE/"sanitizer",dest)
            target=dest/"bf16-all.txt"
            src=target.read_text()
            for bad in [src.replace("step=8","step=7"),src.replace("exit rc=0","exit rc=1"),
                        src.replace("kv_pool=12582912","kv_pool=0"),
                        src.replace("exit rc=0","runtime error: invalid access\nexit rc=0")]:
                self.assertNotEqual(bad,src)
                target.write_text(bad)
                with self.assertRaisesRegex(ValueError,"sanitizer"):
                    sanitized(folder)

    def test_bit_groups_and_boundary(self):
        bits=sum(1<<i for i in (0,1,3,4,15,16,250,1023))
        self.assertEqual(groups(bits,4),sum(1<<i for i in (0,4,12,16,248,1020)))
        self.assertEqual(groups(bits,16),sum(1<<i for i in (0,16,240,1008)))

    def test_no_incremental_value_block_when_aligned(self):
        row={"n":"9","rows":"28","k0":"09","k1":"18","v0":"01","v1":"08"}
        a,b,spill,sk,sv,*_=read_layer(row,"rows",2,1)
        self.assertEqual((a,b,spill,sk,sv),(2/3,1/3,1/3,1.0,1.0))
        with self.assertRaisesRegex(ValueError,"absent"):
            read_layer(dict(row,v1="01"),"rows",2,1)

    def test_partial_tail(self):
        row={"n":"9","rows":"70","k0":"10f","k1":"10f","v0":"01","v1":"100"}
        self.assertEqual(read_layer(row,"shared",8,1)[0],2/3)
        with self.assertRaisesRegex(ValueError,"partial tail"):
            read_layer(dict(row,rows="112"),"shared",8,1)
        with self.assertRaisesRegex(ValueError,"range"):
            read_layer(dict(row,k0="30f"),"shared",8,1)

    def test_merged_footprint(self):
        self.assertEqual(read_layer({"n":8,"rows":28,"k0":"05","k1":"0a","v0":"04","v1":"08"},
                                    "rows",2,1)[0],.5)

    def test_capacity(self):
        tiles=load_tiles(ROOT_DATA)
        for mask in (ALL,0,MIDDLE):
            prev=0
            for n in range(1,1025):
                used,reserved,cache,evict=tile_cache(tiles,n,mask)
                self.assertLessEqual(used,reserved)
                self.assertLessEqual(sum(cache)+reserved,64<<20)
                self.assertGreaterEqual(evict,prev)
                prev=evict
            self.assertEqual(prev,{ALL:25,MIDDLE:47,0:50}[mask])
        self.assertEqual(sum(tile_cache(tiles,1024,0)[2]),41678640)
        self.assertEqual(sum(tile_cache(tiles,1024,MIDDLE)[2]),43249536)

    def test_preserves_slot_sizes(self):
        table=[{k:int(v) for k,v in x.items() if k!="field"} for x in rows(ROOT_DATA/"tiles.csv")]
        slots=assign(table)
        for x in slots:
            self.assertEqual(table[x["tile"]]["bytes"],table[x["original"]]["bytes"])
            self.assertGreater(table[x["tile"]]["layer"],0)

    def test_overflow_or_changed_plan(self):
        tiles=load_tiles(ROOT_DATA)
        raw=(HERE/"layer-runs/register/bf16-all-forced.txt").read_text()
        t=list(map(int,raw.splitlines()[0].split()[8:]))
        with self.assertRaisesRegex(ValueError,"accounting"):
            check_run(raw.replace("kv_pool=12582912","kv_pool=0"),tiles,1016,t,[""]*8,
                      ALL,0,False,256,64)

    def test_unchanged_source_order(self):
        code=program()
        self.assertIn("store_layer(r,layer,position,0,key);",code)
        self.assertIn("reserve_layers(&r->stream, position + count);",code)
        kernels=generate()
        self.assertEqual(kernels.count("unpack("),4)
        self.assertEqual(kernels.count("kv_row("),4)

    def test_reject_shifted_or_missing_micro(self):
        path=HERE/"kernel/validation/rv32.txt"
        src=path.read_text()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"kv.txt"
            for change in [src.replace("round=4","round=3"),src.replace("equal=48","equal=40"),
                           src.replace("hash=","hash=0")]:
                p.write_text(change)
                with self.assertRaises(ValueError):
                    check_log(p)


if __name__=="__main__":
    unittest.main()
