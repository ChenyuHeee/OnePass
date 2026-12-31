#!/usr/bin/env python3
"""Independent tests of the byte lower bound, nestedness, batch order and byte-preserving build."""
from hashlib import sha256
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import build
import check_output
import limits
import width
import boundary
from solve import (ROOT, COUNT, POOL, BODY, VOCAB, BATCH, PAGE, LIMIT, batches, bound, extent,
                   geometry, layout, kv_address, request, frontier, replay, read,
                   token_layout, runner_args, optimum, STEP)


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared,cls.sums=geometry(ROOT)

    def test_bounds(self):
        for args in ((0,1),(8,0),(1024,2),(1,1025)):
            with self.assertRaises(ValueError):
                request(*args,self.shared)
        for layer,pos,value in ((0,0,0),(25,1,0),(1,-1,1),(1,1024,1),(1,0,2)):
            with self.assertRaises(ValueError):
                kv_address(layer,pos,value)

    def test_stack(self):
        self.assertEqual(extent(0),0)
        self.assertEqual(extent(COUNT),POOL)
        prev=[extent(i) for i in range(1,COUNT+1)]
        used=set()
        for n in range(1,LIMIT+1):
            resident,traffic,peak=bound(n)
            totals=[]
            for i in range(1,COUNT+1):
                item=layout(n,i)
                self.assertLessEqual(item["hot_end"],prev[i-1])
                self.assertEqual(prev[i-1]-item["hot_end"],PAGE if n%4==1 else 0)
                self.assertEqual(item["base"]+item["up"]+item["gate"],item["hot_end"])
                prev[i-1]=item["hot_end"]
                totals.append(item["cached"])
                for kind in (0,1):
                    offset=kv_address(i,n-1,kind)
                    self.assertTrue(item["hot_end"]<=offset<offset+512<=item["end"])
                    self.assertEqual(offset%512,0)
                    self.assertNotIn(offset,used)
                    used.add(offset)
            self.assertEqual(sum(totals),resident)
            self.assertEqual(traffic,VOCAB+COUNT*BODY-resident)
            self.assertEqual(peak,BODY-min(totals))
            # To lower the peak by one byte, every slab must gain the next
            # full page relative to the currently least-resident layer.
            self.assertGreater((min(totals)+PAGE)*COUNT,resident)
        self.assertEqual(len(used),49152)

    def test_independent_batch_dynamic_program(self):
        # Fixed final prompt length. Vocab cost occurs once and decode is
        # independent of the prefill partition. Try all predecessors.
        costs=[0]
        for p in range(1,LIMIT+1):
            cached=POOL-((p+3)//4)*COUNT*PAGE
            costs.append(min(costs[j]+COUNT*BODY-(cached if j else 0)
                             for j in range(max(0,p-BATCH),p)))
            schedule=list(batches(p,1))
            actual=sum(COUNT*BODY-(bound(n)[0] if i else 0) for i,(n,_) in enumerate(schedule))
            self.assertEqual(costs[-1],actual,p)

    def test_request(self):
        known=request(2,16,self.shared)
        self.assertEqual(known["optimal"],3443245056)
        self.assertEqual(known["saved_vs_b6"],3241728)
        self.assertEqual(request(8,1,self.shared)["runner"],"B2")
        self.assertEqual(request(9,1,self.shared)["runner"],"B6-first")
        self.assertEqual(list(batches(17,2)),[(1,False),(9,False),(17,True),(18,True)])

    def test_existing_tile_bound(self):
        # Enumerate all subsets by cardinality with an independent bitset.
        quantities=[int(x["bytes"])//144 for x in read(ROOT/"tiles.csv") if x["layer"]=="1"]
        bits=1
        for q in quantities:
            bits|=bits<<q
        for row in frontier(ROOT,self.shared,self.sums):
            limit=row["optimal_cached"]//(144*COUNT)
            value=(bits & ((1<<(limit+1))-1)).bit_length()-1
            self.assertEqual(row["fixed_tile_peak_bound"],BODY-144*value)
            self.assertLessEqual(row["optimal_read"],row["b6_read"])

    def test_replay(self):
        logs=list(replay(ROOT,self.shared))
        self.assertIn(len(logs),(109,136))
        self.assertEqual({r["difference"] for r in logs},{0})

    def test_original_contract_mismatch_kept(self):
        bad=ROOT/"planner/default-contract"
        regular=ROOT/"planner/check"
        versions=[{r[66:]:r[:64] for r in (f/"build.txt").read_text().splitlines()[1:]}
                  for f in (bad,regular)]
        for key in versions[0]:
            if key not in {"build.py","a7-qwen-pages","check-pages"}:
                self.assertEqual(versions[0][key],versions[1][key],key)
        data=(build.HERE/"build.py").read_bytes()
        self.assertEqual(sha256(data.replace(b'"-ffp-contract=off",',b'')).hexdigest(),versions[0]["build.py"])
        a,b=[check_output.signature((f/"output.txt").read_text()) for f in (bad,regular)]
        self.assertEqual([x.split()[1] for x in a[0]],[x.split()[1] for x in b[0]])
        self.assertNotEqual(a[1],b[1])
        self.assertEqual(len(a[1]),16)
        self.assertEqual((bad/"addresses.txt").read_bytes(),(regular/"addresses.txt").read_bytes())

    def test_correctness_vector(self):
        check_output.verify(ROOT,ROOT/"planner/check")

    def test_deferred_addresses(self):
        for n in range(1,LIMIT+1):
            items=[token_layout(n,i) for i in range(1,COUNT+1)]
            self.assertEqual((items[0]["base"],items[-1]["end"]),(0,POOL))
            self.assertEqual(sum(r["kv"] for r in items),n*STEP)
            self.assertEqual(sum(r["cached"] for r in items),POOL-n*STEP)
            self.assertEqual(max(r["cached"] for r in items)-min(r["cached"] for r in items),4)
            for i,x in enumerate(items):
                self.assertEqual(x["hot_end"]%4,0)
                self.assertEqual(x["hot_end"]+1024,token_layout(n-1,i+1)["hot_end"])
                self.assertEqual(x["base"],items[i-1]["end"] if i else 0)

    def test_deferred_limits(self):
        for p,g in ((0,1),(1,0),(1,1025),(1024,2)):
            for func in (optimum,runner_args):
                with self.assertRaises(ValueError):
                    func(p,g)
        self.assertEqual(optimum(2,16),3442335744)
        self.assertEqual(optimum(1023,2),19148056576)
        self.assertEqual(optimum(1,1),COUNT*BODY+VOCAB)
        self.assertIn("--policy B2 ",runner_args(8,1))
        self.assertNotIn("--fill",runner_args(8,1))
        self.assertIn("B6 --fill first",runner_args(9,1))
        self.assertIn("--ctx 1024 --new 9",runner_args(1016,9))

    def test_all_requests(self):
        # This sweep includes a DP over every possible prefill cut, and
        # extends every prompt's solution by all its legal decode lengths.
        rows=limits.sweep(ROOT)
        self.assertEqual([r["shapes"] for r in rows],[524800]*6)
        self.assertEqual([r["saved"] for r in rows[:3]],[18971680,29785120,33840160])
        self.assertEqual([(r["prompt"],r["output"]) for r in rows],[(441,1)]*3+[(1,1024)]*3)

    def test_deferred_vectors(self):
        saved=ROOT/"planner/deferred"
        limits.verify_logs(ROOT,saved)
        with TemporaryDirectory() as dst,redirect_stdout(StringIO()):
            copy=Path(dst)/"copy"
            shutil.copytree(saved,copy)
            for name,before,after in [("short","hit_bytes=67059712","hit_bytes=67059711"),
                                      ("limit","kv_pool=25165824","kv_pool=25165823"),
                                      ("limit","logits=","wrong=")]:
                file=copy/(name+".txt")
                raw=file.read_text()
                self.assertIn(before,raw)
                file.write_text(raw.replace(before,after,1))
                with self.assertRaises(ValueError):
                    limits.verify_logs(ROOT,copy)
                file.write_text(raw)

    def test_width_tradeoff(self):
        self.assertEqual(width.SCRATCH,34964)
        self.assertEqual(width.capacity(239),POOL)
        self.assertEqual(width.capacity(240),POOL-PAGE)
        self.assertEqual(width.choose(64,2),(490170368,64,POOL))
        for p,g,k in [(512,16,512),(512,17,256),(512,239,256),(512,240,239),(1024,1,1024)]:
            self.assertEqual(width.choose(p,g)[1],k)
        for args in [(0,1),(1,0),(1024,2),(1025,1)]:
            with self.assertRaises(ValueError):
                width.choose(*args)

    def test_joint_slab_limits(self):
        for k in range(1,LIMIT+1):
            pool=width.capacity(k)
            self.assertLessEqual(pool+width.FIXED+k*width.SCRATCH,width.BUDGET)
            self.assertLessEqual(pool,POOL)
            least=pool//(COUNT*4)*4-1024*LIMIT
            most=(pool//(COUNT*4)+1)*4-1024
            self.assertGreater(least,524160+504)
            self.assertLess(most,524160+4864*504)

    def test_width_against_direct_cost(self):
        # No triangular formula here. Traverse each pass boundary explicitly.
        for p,g in ((2,16),(63,2),(240,5),(512,17),(601,193),(768,128),(896,128),(1024,1)):
            choices=[]
            for k in range(1,p+1):
                pool=width.capacity(k)
                ends=list(range((p-1)%k+1,p+1,k))+list(range(p+1,p+g))
                reads=g*VOCAB+COUNT*BODY*len(ends)-sum(pool-n*STEP for n in ends[:-1])
                choices.append((reads,k,pool))
            self.assertEqual(min(choices),width.choose(p,g))

    def test_width_controls(self):
        root=ROOT/"planner"
        digest=(root/"policy.sha256").read_text()[:64]
        width.verify_logs(ROOT,root/"joint",root/"joint-rv32",digest)
        boundary.check(ROOT,root/"boundary")


if __name__=="__main__":
    unittest.main()
