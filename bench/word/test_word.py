"""The 4-byte permutation must preserve the ordered dot products and the decision rule."""
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import verify as v


def nibble_dot(values,inputs):
    # Independent 32-bit arithmetic. Inputs are the shifted quantized values.
    total=0
    for k in range(0,64,16):
        partial=0
        for start in (k,k+8):
            bits=sum(values[start+j]<<(j*4) for j in range(8))
            for j in range(4):
                pair=inputs[start+j]<<16 | inputs[start+j+4]
                partial+=pair*((bits>>(j*4))&0xf000f)
        total+=(partial&0xffffffff)>>16
    return total


class Word(unittest.TestCase):
    def test_nibbles(self):
        for i in range(64):
            for value in range(16):
                w=[0]*64
                w[i]=value
                x=[(j*59+11)%255 for j in range(64)]
                self.assertEqual(nibble_dot(w,x),value*x[i])
        self.assertEqual(nibble_dot([15]*64,[254]*64),64*15*254)

    def test_selection(self):
        def record(t):
            item=dict.fromkeys(("first_s","total_s","decode_matvec_s","decode_wait_s","decode_read_s",
                               "decode_worker_cpu_s","decode_mib","decode_requests","peak_rss_mib"),Decimal(1))
            return dict(item,decode_s=Decimal(t),mode="direct",bypasses=0,
                        decode_payload=632487744,decode_issued=632503296)
        base={key:record("310" if key[0]=="b" else "290") for key in v.ORDER}
        self.assertTrue(v.paired(base)[1])
        for field,err in (("bypasses",1),("decode_s",310),("decode_s",320)):
            self.assertFalse(v.paired({**base, "w1":dict(base["w1"],**{field:err})})[1])
        for field,err in (("mode","stock"),("decode_payload",632487743),("decode_issued",632503808)):
            with self.assertRaises(ValueError):
                v.paired({**base, "b2":dict(base["b2"],**{field:err})})

    @unittest.skipUnless((v.DATA/"raw/word.sd").exists(),"A7 direct-read logs pending")
    def test_reported_row_location(self):
        text=(v.DATA/"raw/word-w1.txt").read_text()
        before,tail=text.split("\nTOKEN ",1)
        counts,events=v.slots.replay(v.g,text,"w1")
        self.assertEqual(len(events),52)
        self.assertEqual([s["focus_rows"] for s in v.slots.focus(v.g,counts,events,2,4)],[37368])
        for field,change in (("slot=0","slot=1"),("row=672 ","row=673 ")):
            self.assertIn(field,tail)
            with self.assertRaises(ValueError):
                v.slots.replay(v.g,before+"\nTOKEN "+tail.replace(field,change,1),"w1")

    def test_source(self):
        with TemporaryDirectory() as d:
            folder=Path(d)/"src"
            v.word.stage(folder)
            rows=v.hashes(v.DATA/"raw/validation/build.txt")
            for name in v.word.BASE:
                self.assertEqual(v.digest(folder/name),rows[name])
            with self.assertRaises(FileExistsError):
                v.word.stage(folder)


if __name__=="__main__":
    unittest.main()
