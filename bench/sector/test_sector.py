"""A broken join, a failed open or a missing recovery must never be called an improvement."""
import unittest

import verify as v
import estimate as e
from replay import account


class SectorTest(unittest.TestCase):
    def test_request_packing(self):
        # Compare the closed form with all distributions of a small budget.
        from itertools import product
        for cap in (1,2,3,4):
            for slot in range(1,11):
                for calls in range(1,4):
                    for n in range(10):
                        peak=max(sum(min(x*cap,slot) for x in share)
                                 for share in product(range(n+1),repeat=calls) if sum(share)==n)
                        self.assertEqual(peak,v.extents.capacity(calls,n,slot,cap))

    def test_possible_breaks(self):
        x=v.extents
        data=x.derive()
        self.assertEqual({r["fixed_read_min_requests"] for r in data["extents.csv"]},{3258})
        self.assertEqual([r["short_sectors"] for r in data["slot-bound.csv"]],[70,17])
        self.assertEqual([(r["calls"],r["fixed_read_min_requests"]) for r in data["buffer.csv"][:5]],
                         [(3257,3258),(1641,3258),(845,3258),(435,3258),(242,3258)])
        # Witness for a 252-cluster prefix: shift the third transfer in DOWN.
        self.assertEqual(sum(x.data_requests(a,b,2264)
                            for a,b in x.pieces(0,4788,1024)),39)
        ends=[0,1024,2048,3032,4056,4788]
        self.assertEqual(sum(x.data_requests(a,b,2264)
                            for a,b in zip(ends,ends[1:]) if 0<b-a<=1024),38)
        self.assertEqual(x.data_requests(0,128,0),1)
        self.assertEqual(x.data_requests(0,128,128),1)
        self.assertEqual(x.data_requests(0,128,127),2)
        with self.assertRaises(ValueError):
            x.breaks(x.CARD.read_text().replace("contiguous_runs=2","contiguous_runs=3"))

    def test_bytes(self):
        plan,steps=account(2,4)
        a=e.shape(plan,steps[1],"direct")
        self.assertEqual(a,dict(pos="2",mode="direct",calls="435",issued_bytes="210809856",
                     bridge_count="360",bridge_bytes="212664",max_bridge="2400"))
        self.assertEqual(sum(x["payload"] for x in e.cold(plan,steps[1])),210805056)
        for p in (1,2,3,4,5,63,64,65,239,240,241,242,512,1023):
            plan,steps=account(p,2)
            parts=list(e.cold(plan,steps[1]))
            self.assertEqual(sum(t["wire_bytes"] for t in parts),
                             512*e.g.sectors(e.g.read_ranges(plan,steps[1])))
            for t in parts:
                self.assertLessEqual(t["wire_start"],t["first_byte"])
                self.assertEqual(t["wire_start"]%512,0)
                self.assertLess(t["first_byte"]-t["wire_start"],512)
                self.assertEqual(t["wire_bytes"]%512,0)
                self.assertLess((t["min_calls"]-1)*(1<<19),t["wire_bytes"])
                self.assertLessEqual(t["wire_bytes"],t["min_calls"]*(1<<19))
                self.assertLess(t["max_copy"],2736)

    def test_reject(self):
        evidence=(v.DATA/"raw/validation/qemu-direct-fault.txt").read_text()
        ref=v.reference("qemu")
        v.validate(evidence,"direct",ref,offline=True,damaged=True)
        for head,changed in (("bridge_bytes=212664","bridge_bytes=212665"),
                             ("issued_bytes=210809856","issued_bytes=210810368"),
                             ("mode=direct","mode=framed"),("bypasses=0","bypasses=1"),
                             ("row=1040 from=read","row=1040 from=cache"),
                             ("fallback_rows=4","fallback_rows=3"),("TOKEN 264","TOKEN 265")):
            with self.subTest(old=head):
                self.assertIn(head,evidence)
                with self.assertRaises(ValueError):
                    v.validate(evidence.replace(head,changed,1),"direct",ref,offline=True,damaged=True)

    def test_prediction(self):
        projection=v.forecast.projected()
        self.assertEqual([row["predicted_cpu_saving_s"] for row in projection],["33.480144","33.976682"])
        step=v.forecast.schedule()[0]
        self.assertEqual((step["min_requests"],step["unmerged_min_requests"]),(3217,3257))
        calls={}
        for mode,t in (("f",60),("d",25)):
            for key in ("1","2"):
                calls[mode+key]=dict(decode_issued=632503296,decode_worker_cpu_s=t,
                                     decode_wait_s=2,decode_s=290+t,bypasses=0)
        result=v.forecast.compare(calls)
        self.assertEqual(result[0]["observed_cpu_saving_s"],35)
        self.assertEqual(str(result[0]["cpu_observed_minus_predicted_s"]),"1.519856")
        calls["d2"]["bypasses"]=1
        calls["f1"]["decode_worker_cpu_s"]=-1
        self.assertTrue(all(x["observed_cpu_saving_s"]=="" for x in v.forecast.compare(calls)))
        calls["d2"]["decode_issued"]+=512
        with self.assertRaises(ValueError):
            v.forecast.compare(calls)

    def test_reversal(self):
        d={}
        for key in v.ORDER:
            rec=dict.fromkeys(("decode_worker_cpu_s","decode_wait_s","decode_read_s",
                               "decode_mib","decode_requests","total_s"),1)
            d[key]=dict(**rec,mode=v.MODES[key[0]],decode_s=dict(s=103,f=102,d=98)[key[0]],bypasses=0)
        self.assertTrue(v.compare(d)[1])
        d["d2"]["bypasses"]=1
        self.assertFalse(v.compare(d)[1])
        d["d2"]["bypasses"]=0
        d["d2"]["decode_s"]=102
        self.assertFalse(v.compare(d)[1])


if __name__=="__main__":
    unittest.main()
