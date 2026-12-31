"""Tie seven build-time shell wrappers to their recorded and distributed bytes.

The build transcripts stay byte-for-byte intact. No equivalence is allowed for a
kernel, an input, a binary or a measurement. See docs/public/README.md.
"""
from hashlib import sha256
from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/public"
WRAPPERS = {
    "bench/slots/build.sh", "bench/kv/build.sh", "bench/planner/cross.sh",
    "onepass/cross.sh", "results/onepass/packed/cross.sh",
    "results/onepass/separate/cross.sh", "results/onepass/portable/source/cross.sh",
}


def index():
    changes = {}
    with (PUBLIC / "changes.tsv").open(encoding="utf-8", newline="") as src:
        for item in csv.DictReader(src, delimiter="\t"):
            path, a, b = item["file"], item["recorded_sha256"], item["published_sha256"]
            if (path in changes or str(Path(path)) != path or Path(path).is_absolute()
                    or ".." in Path(path).parts or a == b or not re.fullmatch("[0-9a-f]{128}", a+b)):
                raise ValueError("invalid provenance entry: " + path)
            changes[path] = (a, b)
    return changes


def matches(path, recorded):
    """Compare a build input, permitting only the documented host image rename."""
    current = sha256(path.read_bytes()).hexdigest()
    if recorded == current:
        return True
    key = path.resolve().relative_to(ROOT).as_posix()
    return key in WRAPPERS and (recorded, current) == index().get(key)


def verify():
    changes = index()
    if not WRAPPERS <= changes.keys():
        raise ValueError("incomplete list of historical wrappers")
    count = 0
    for name, (old, public) in changes.items():
        path = ROOT / name
        if path.is_symlink() or ROOT not in path.resolve().parents:
            raise ValueError("unexpected public source path " + name)
        if sha256(path.read_bytes()).hexdigest() != public:
            raise ValueError("distributed file changed: " + name)
        if name in WRAPPERS and (not matches(path, old) or matches(path, "0"*64)):
            raise ValueError("unexpected wrapper identity: " + name)
        if path.name != "SHA256SUMS":
            continue
        original = (PUBLIC / "manifests" / (path.parent.name + ".sha256")).read_bytes()
        if sha256(original).hexdigest() != old:
            raise ValueError("historical manifest changed: " + name)
        projected = []
        for row in original.decode("utf-8").splitlines():
            digest, target = row.split("  ", 1)
            if target in changes:
                before, after = changes[target]
                if digest != before:
                    raise ValueError("unmatched historical input: " + target)
                digest = after
            projected.append(digest + "  " + target + "\n")
        if "".join(projected).encode() != path.read_bytes():
            raise ValueError("unexplained inventory difference: " + name)
        count += 1
    if count != 11:
        raise ValueError("incomplete manifest chain")
    print(f"{count} historical manifests reconciled, {len(WRAPPERS)} launchers matched to build records.")


if __name__ == "__main__":
    verify()
