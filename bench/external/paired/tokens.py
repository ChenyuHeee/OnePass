#!/usr/bin/env python3
"""Resolve where the two Qwen formats diverge using the source tokenizer."""
from argparse import ArgumentParser
import csv
import hashlib
from pathlib import Path
import re
from tokenizers import Tokenizer

p = ArgumentParser(description=__doc__)
p.add_argument("tokenizer",type=Path)
p.add_argument("raw",type=Path,help="paired/raw/b1/512")
p.add_argument("out",type=Path)
a = p.parse_args()
if hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()!="c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539":
    raise ValueError("expected Qwen2.5-0.5B tokenizer")
tok = Tokenizer.from_file(str(a.tokenizer))
ids = [int(t) for t in re.findall(r"^TOKEN (\d+) ",(a.raw/"long-B3.stdout").read_text(),re.M)]
sentence = (a.raw/"long-llama.stdout").read_text().rstrip("\n")
other = tok.encode(sentence,add_special_tokens=False).ids
decode = lambda xs: tok.decode(xs,skip_special_tokens=False)
if len(ids)!=16 or len(other)!=16 or decode(other)!=sentence or decode(ids[:3])!=" a time,":
    raise ValueError("unexpected Qwen outputs")
with a.out.open("x",newline="") as f:
    w = csv.writer(f,lineterminator="\n")
    w.writerow(["position","compact_id","compact_text","gguf_reencoded_id","gguf_text"])
    for i,(x,y) in enumerate(zip(ids,other),1):
        w.writerow([i,x,decode([x]),y,decode([y])])
print("compact",decode(ids))
print("GGUF   ",sentence)
