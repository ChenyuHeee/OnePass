#!/usr/bin/env python3
"""Run model-backed equivalence checks. Output paths must be fresh."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import re
import subprocess
import tempfile


def digest(file):
    with file.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
        return h.hexdigest()


def signature(log):
    return re.findall(r"^TOKEN .+$", log, re.M), re.findall(r" logits=([0-9a-f]+)", log)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("fallback", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sums", type=Path)
    a = parser.parse_args()
    sums = a.sums or Path(str(a.model)+".sums")
    a.directory.mkdir(exist_ok=False, parents=True)
    files = [a.runner, a.model, sums, a.fallback]
    manifest = "".join(f"{digest(f)}  {f.name}\n" for f in files)
    (a.directory/"inputs.sha256").write_text(manifest)
    print(manifest, end="")
    short = ["12522", "5193"]
    long = short + "264 882 11 1052 572 264".split()
    common = ["--profile", "--cache-mib", "64", "--tile-kib", "512", "--ctx", "16",
              "--budget-mib", "80", "--sums", str(sums), "--fallback", str(a.fallback)]

    def run(label, opts, prompt=short, expect=0):
        cmd = [str(a.runner.resolve()), *common, *opts, str(a.model), *prompt]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (a.directory/(label+".txt")).write_bytes(proc.stdout)
        if proc.returncode != expect:
            raise RuntimeError(f"{label} exit {proc.returncode}: {proc.stdout[-600:]!r}")
        return proc.stdout.decode()

    with tempfile.TemporaryDirectory() as tmp:
        layout = str(Path(tmp)/"packed.a7layout")
        run("pack", ["--policy", "B5", "--make-layout", layout], [])
        (a.directory/"layout.sha256").write_text(digest(Path(layout))+"  packed.a7layout\n")
        ref = run("legacy", ["--new", "3"])
        assert re.findall(r"^TOKEN (\d+) ", ref, re.M) == ["264", "882", "11"]
        assert len(signature(ref)[1]) == 3
        for n in range(7):
            label = f"B{n}"
            opts = ["--policy", label, "--new", "3"]
            if n == 5:
                opts += ["--layout", layout]
            log = run(label, opts)
            assert signature(log) == signature(ref), label
            print(label, "3/3 tokens, top five and full-logit checksums agree", flush=True)
            if n >= 3:
                assert signature(run(label+"-first", opts+["--fill", "first"])) == signature(ref)
            if n in (3, 5):
                assert signature(run(label+"-chunk", opts+["--fill", "chunk"])) == signature(ref)

        ref = run("long4", ["--policy", "B3", "--batch", "4", "--new", "2"], long)
        eight = run("long8", ["--policy", "B3", "--batch", "8", "--new", "2"], long)
        assert len(signature(ref)[1]) == 2 and signature(eight) == signature(ref)
        for fill in ["eager", "first"]:
            dyn = run("long6"+("-first" if fill=="first" else ""),
                      ["--policy", "B6", "--pool-kib", "65400", "--ctx", "1024",
                       "--fill", fill, "--batch", "4", "--new", "2"], long)
            assert signature(dyn) == signature(ref)
            assert re.findall(r" evicted=(\d+)",dyn) == ["0", "0", "1"]
        assert "exceed B6 pool" in run("pool-limit", ["--policy", "B6", "--pool-kib", "95"], expect=1)
        assert "budget" in run("budget-limit", ["--policy", "B3", "--budget-mib", "12"], expect=1)
        assert "does not match" in run("wrong-layout", ["--policy", "B5", "--layout", layout,
                                                       "--tile-kib", "256"], expect=1)
        # Mutate only the host scratch sidecar, never the source weights.
        with open(layout, "r+b") as f:
            f.seek(4096)
            damaged = bytes([f.read(1)[0] ^ 1])
            f.seek(4096)
            f.write(damaged)
        log = run("bad-row", ["--policy", "B5", "--layout", layout, "--new", "3"])
        assert signature(log) == signature(run("B3-control", ["--policy", "B3", "--new", "3"]))
        assert "fallback_rows=1" in log and "retry_row" in log
        with open(layout, "r+b") as f:
            f.truncate(4096)
        assert "does not match" in run("truncated", ["--policy", "B5", "--layout", layout], expect=1)
    print("batch, growth, budgets, sidecar binding, recovery and truncation checks passed")


if __name__ == "__main__":
    main()
