#!/bin/sh
# Run from the repository root. Keep the tensor aggregates and input identities.
set -eu
test "$#" = 2 || { echo "usage: sh onepass/paths.sh MODEL NEW_DIR" >&2; exit 2; }
test -f "$1" && test -f "$1.sums" && test ! -e "$2"
mkdir -p "$2"
: "${CC:=cc}"
"$CC" --version >"$2/compiler.txt"
"$CC" -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I. onepass/paths.c compact.c -lm -o "$2/paths"
python3 - "$1" "$2" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,'onepass')
from replay import MODEL, check, digest
model, out = map(Path,sys.argv[1:])
inputs=[(model,"model.a7q4c"),(Path(str(model)+".sums"),"model.a7q4c.sums"),(out/"paths","paths")]
files = "onepass/paths.c onepass/paths.sh kernel.h model.h compact.h compact.c weights-check.h"
inputs += [(Path(p),p) for p in files.split()]
hashes=[(digest(f),n) for f,n in inputs]
check(tuple(x[0] for x in hashes[:2])==MODEL,"wrong weights or checksums")
(out/"inputs.sha256").write_text("".join(f"{h}  {n}\n" for h,n in hashes))
PY
"$2/paths" "$1" "$1.sums" >"$2/rows.csv"
