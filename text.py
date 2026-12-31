"""Encode prompts and decode A7 token IDs with the original Qwen tokenizer."""
import argparse
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("encode")
    encode.add_argument("text")
    decode = commands.add_parser("decode")
    decode.add_argument("ids", nargs="*", type=int, help="omit to read TOKEN lines from stdin")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.command == "encode":
        print(*tokenizer.encode(args.text, add_special_tokens=False).ids)
    else:
        ids = args.ids or [int(i) for i in re.findall(r"^TOKEN (\d+)\b", sys.stdin.read(), re.M)]
        if not ids:
            parser.error("no token IDs to decode")
        print(tokenizer.decode(ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
