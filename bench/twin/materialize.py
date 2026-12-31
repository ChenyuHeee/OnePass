"""Create a clean twin-row source tree from H, checking all base sources against its build log."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=spec_from_file_location("word_source",HERE.parent/"word/materialize.py")
word=module_from_spec(spec)
spec.loader.exec_module(word)
FILES=("probe.h","twin.S","twin.h")
BASE=word.BASE+["onepass/"+file for file in FILES]


def stage(folder):
    word.stage(folder)
    old=(ROOT/"results/20261230-word/raw/validation/build.txt").read_text()
    for file in word.BASE:
        if sha256((folder/file).read_bytes()).hexdigest()+"  "+file not in old.splitlines():
            raise ValueError("changed H input "+file)
    patch=HERE/"twin.patch"
    paths=re.findall(r"^(?:--- a/|\+\+\+ b/)(.*)$",patch.read_text(),re.M)
    if paths!=["onepass/"+f for f in ("check.c","main.c","Makefile") for _ in range(2)]:
        raise ValueError("unexpected twin row patch")
    subprocess.run(["patch","-s","-F","0","-p1","-i",str(patch)],cwd=folder,check=True)
    for file in (*FILES,"count.c"):
        (folder/"onepass"/file).write_bytes((HERE/file).read_bytes())


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("new_folder",type=Path)
    stage(cli.parse_args().new_folder)
