"""Flip one byte on each side of transfer boundaries in a fresh private copy only."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shutil


def locations():
    tile=512*1024
    pos=4096+2*(896+24*(3*896+2*128))
    offsets={}
    for l in range(24):
        for name,n,width in (("q",896,504),("k",128,504),("v",128,504),("o",896,504),("gate",4864,504),
                             ("up",4864,504),("down",896,2736)):
            pos=(pos+4095)//4096*4096
            offsets[l,name]=pos
            pos+=n*width
    head=(pos+4095)//4096*4096
    for base,stride,number,which in ((offsets[0,"up"],504,1,-1),(offsets[0,"down"],2736,1,1),
                                      (head,504,2,1),(head,504,3,-1)):
        cut=number*tile
        row=cut//stride
        if not (row*stride<cut-1 and cut+1<(row+1)*stride):
            raise ValueError("row does not straddle the read boundary")
        yield base+cut+which, base+row*stride, stride


def inject(model,output):
    with model.open("rb") as src,output.open("xb") as dst:
        shutil.copyfileobj(src,dst)
    with output.open("r+b") as f:
        for offset, row, stride in locations():
            f.seek(offset)
            value=f.read(1)[0]
            f.seek(offset)
            f.write(bytes([value^1]))
            print(f"flip offset={offset} row_at={row} stride={stride}")
    h=sha256()
    with output.open("rb") as src:
        for b in iter(lambda:src.read(1<<20),b""):
            h.update(b)
    print("damaged_sha256="+h.hexdigest())


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    inject(a.model,a.output)
