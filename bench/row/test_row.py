"""Check the modular construction independently of the compiled source."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import shutil
import verify as v


class Rows(unittest.TestCase):
    def test_edges(self):
        for head in range(54):
            body=(64<<20)-head*524160
            slab=body//96*4
            self.assertEqual(body-24*slab,64)
            self.assertEqual(slab%8,0)
            q=[0]+[((24-i)*(slab//8)*pow(63,-1,256)+128)%256-128 for i in range(1,25)]
            edges=[0]+[body-(24-i)*slab+504*q[i] for i in range(1,25)]
            self.assertEqual(edges[-1],body)
            self.assertTrue(all((body-edge)%2048==0 for edge in edges[1:]))
            self.assertEqual(sum(b-a for a,b in zip(q,q[1:])),0)
            self.assertTrue(all(b-a>(1024*1024) for a,b in zip(edges,edges[1:])))
            for i in range(1,25):
                self.assertEqual(edges[i]-edges[i-1],slab+(q[i]-q[i-1])*504+64*(i==1))

    def test_bad_evidence(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"evidence"
            shutil.copytree(v.DATA/"raw/validation",p)
            v.offline(p)
            for tag,old,new in (("qemu-check","60928","60416"),("qemu-story","slots=0,2048","slots=0,0"),
                                ("qemu-cut","head=524160","head=0"),("sanitize-tail","score_bytes=57344",
                                 "score_bytes=4096"),("build","  onepass/attention.h","  onepass/other.h")):
                f=p/(tag+".txt")
                text=f.read_text()
                self.assertIn(old,text)
                f.write_text(text.replace(old,new,1))
                with self.assertRaises((ValueError, KeyError)):
                    v.offline(p)
                f.write_text(text)


if __name__=="__main__":
    unittest.main()
