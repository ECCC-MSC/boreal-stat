"""boreal-stat CLI (also invoked as ``boreal-io stats``)."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="boreal.stat")
    p.add_argument("path", help="FST file")
    args = p.parse_args(argv)
    from boreal.stat import fststats

    for i, s in enumerate(fststats(args.path)):
        print(f"[{i}] min={s.min:.6g} max={s.max:.6g} mean={s.mean:.6g} stdev={s.stdev:.6g} n={s.count}")
    return 0
