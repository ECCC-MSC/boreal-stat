#!/usr/bin/env python3
"""Build boreal-stat scorecard HTML + docs from Mojo_vs_rdiag.md.

Writes:
  out/scorecard/index.html      — validations (max|Δ|, match, OK)
  out/scorecard/speedups.html   — wall + kernel speedup buckets
  docs/SCOREBOARD.md
  docs/SPEEDUPS.md
  docs/TOLERANCES.md

Example::

    python scripts/write_scorecard_html.py
    pixi run scorecard
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "inspiration" / "r.diag" / "docs" / "Mojo_vs_rdiag.md"
OUT_DIR = ROOT / "out" / "scorecard"
DOCS_DIR = ROOT / "docs"

RTOL = 1e-4
ATOL = 1e-3

_BUCKETS: list[tuple[str, str, float | None, float | None]] = [
    ("50x+", ">= 50x faster", 50.0, None),
    ("10x+", "10-50x faster", 10.0, 50.0),
    ("2x+", "2-10x faster", 2.0, 10.0),
    ("on par", "within 2x", 0.5, 2.0),
    ("2x-", "2-10x slower", 0.1, 0.5),
    ("10x-", "10-50x slower", 0.02, 0.1),
    ("50x-", ">= 50x slower", None, 0.02),
]

_CSS = """
body{font-family:sans-serif;margin:1.5rem;background:#111;color:#eee;max-width:72rem}
h1{font-size:1.35rem} h2{font-size:1.05rem;margin-top:1.6rem;border-bottom:1px solid #333;padding-bottom:0.3rem}
a{color:#7ec8e3} .meta{color:#bbb;font-size:0.9rem}
ul{line-height:1.55} li{margin:0.25rem 0}
code, .mono{font-family:ui-monospace,monospace;font-size:0.88rem}
table{border-collapse:collapse;width:100%;font-size:0.9rem;margin:1rem 0}
th,td{border:1px solid #333;padding:0.35rem 0.55rem;text-align:left}
th{background:#1a1a1a;position:sticky;top:0}
tr:nth-child(even){background:#161616}
.ok{color:#8f8} .fail{color:#f88} .bit{color:#8cf}
.empty{color:#888;font-style:italic}
"""


@dataclass
class Row:
    feature: str
    legacy: str
    wall_s: float | None
    io_s: float | None
    compute_s: float | None
    mojo_kernel_s: float | None
    mojo_load_s: float | None
    load_kernel_s: float | None
    speedup_wall: float | None
    speedup_kernel: float | None
    max_abs_delta: float | None
    ok: bool
    kernel_io_bound: bool = False


def _parse_float(cell: str) -> float | None:
    s = cell.strip().replace("**", "").replace(",", "")
    if not s or s.lower() in {"n/a", "—", "-"}:
        return None
    # "n/a (I/O-bound)" etc.
    if s.lower().startswith("n/a"):
        return None
    m = re.match(r"^([0-9.eE+-]+)", s)
    if not m:
        return None
    return float(m.group(1))


def _parse_speedup(cell: str) -> tuple[float | None, bool]:
    """Return (speedup, io_bound)."""
    s = cell.strip().replace("**", "")
    if "i/o-bound" in s.lower():
        return None, True
    if not s or s.lower().startswith("n/a"):
        return None, False
    m = re.search(r"([0-9.eE+-]+)\s*×", s)
    if m:
        return float(m.group(1)), False
    m = re.match(r"^([0-9.eE+-]+)", s)
    if m:
        return float(m.group(1)), False
    return None, False


def _parse_ok(cell: str) -> bool:
    return cell.strip().lower().startswith("yes")


def parse_results_table(md_text: str) -> list[Row]:
    """Parse the Results markdown table from Mojo_vs_rdiag.md."""
    # Find ## Results section then the table.
    m = re.search(r"^## Results\s*$", md_text, re.MULTILINE)
    if not m:
        raise ValueError("no ## Results section in source markdown")
    rest = md_text[m.end() :]
    lines = rest.splitlines()
    # Skip blank lines until header
    i = 0
    while i < len(lines) and not lines[i].strip().startswith("|"):
        i += 1
    if i >= len(lines):
        raise ValueError("no Results table found")
    i += 1  # skip header row
    if i < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i].strip()):
        i += 1

    rows: list[Row] = []
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 12:
            continue
        # Feature | Legacy CLI | wall | I/O≈ | compute≈ | Mojo kernel | Mojo load |
        # load+kernel | Speedup wall | Speedup kernel | max|Δ| | OK
        feat = cells[0].strip("`").strip()
        legacy = cells[1].strip("`").strip()
        sw, _ = _parse_speedup(cells[8])
        sk, io_bound = _parse_speedup(cells[9])
        rows.append(
            Row(
                feature=feat,
                legacy=legacy,
                wall_s=_parse_float(cells[2]),
                io_s=_parse_float(cells[3]),
                compute_s=_parse_float(cells[4]),
                mojo_kernel_s=_parse_float(cells[5]),
                mojo_load_s=_parse_float(cells[6]),
                load_kernel_s=_parse_float(cells[7]),
                speedup_wall=sw,
                speedup_kernel=sk,
                max_abs_delta=_parse_float(cells[10]),
                ok=_parse_ok(cells[11]),
                kernel_io_bound=io_bound,
            )
        )
    if not rows:
        raise ValueError("Results table parsed zero rows")
    return rows


def parse_meta(md_text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for key, pat in (
        ("host", r"\*\*Host:\*\*\s*`([^`]+)`"),
        ("pbs", r"\*\*PBS_JOBID:\*\*\s*`([^`]+)`"),
        ("fixture", r"\*\*Fixture grid:\*\*\s*(.+)"),
        (
            "parity",
            r"\*\*Parity gate:\*\*\s*`([^`]+)`(?:,\s*`([^`]+)`)?",
        ),
    ):
        m = re.search(pat, md_text)
        if not m:
            continue
        if key == "parity" and m.lastindex and m.lastindex >= 2 and m.group(2):
            meta[key] = f"{m.group(1)}, {m.group(2)}"
        else:
            meta[key] = m.group(1).strip()
    return meta


def match_label(row: Row) -> str:
    d = row.max_abs_delta
    if d is not None and d == 0.0:
        return "bit-identical"
    return f"allclose rtol={RTOL:g} atol={ATOL:g}"


def _bucket_rows(
    timed: list[tuple[str, float]],
) -> list[tuple[str, str, list[tuple[str, float]]]]:
    out: list[tuple[str, str, list[tuple[str, float]]]] = []
    for title, subtitle, lo, hi in _BUCKETS:
        bucket: list[tuple[str, float]] = []
        for name, s in timed:
            if lo is not None and s < lo:
                continue
            if hi is not None and s >= hi:
                continue
            bucket.append((name, s))
        bucket.sort(key=lambda x: -x[1])
        out.append((title, subtitle, bucket))
    return out


def _fmt_speed(v: float | None, *, io_bound: bool = False) -> str:
    if io_bound:
        return "n/a (I/O-bound)"
    if v is None:
        return "n/a"
    return f"{v:.3g}×"


def _fmt_delta(v: float | None) -> str:
    if v is None:
        return "n/a"
    if v == 0.0:
        return "0"
    return f"{v:.3e}"


def write_index_html(out: Path, rows: list[Row], meta: dict[str, str]) -> Path:
    n_ok = sum(1 for r in rows if r.ok)
    n_bit = sum(1 for r in rows if r.max_abs_delta == 0.0)
    host = meta.get("host", "?")
    parity = meta.get("parity", f"rtol={RTOL} atol={ATOL}")
    lines = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'><title>boreal-stat scorecard — validations</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>boreal-stat scorecard — validations</h1>",
        "<p class='meta'><a href='speedups.html'>Speedups →</a></p>",
        "<p class='meta'>Mojo kernels in <code>boreal.stat.rdiag</code> vs classic "
        f"<code>r.diag</code> Fortran/C. Host <code>{host}</code>. "
        f"Parity gate: <code>{parity}</code> on decoded float fields.</p>",
        f"<p class='meta'><strong>{n_ok}/{len(rows)}</strong> OK · "
        f"<strong>{n_bit}</strong> bit-identical (<code>max|Δ|=0</code>)</p>",
        "<table>",
        "<thead><tr><th>Op</th><th>Legacy CLI</th><th>max|Δ|</th><th>Match</th><th>OK</th></tr></thead><tbody>",
    ]
    for r in rows:
        ml = match_label(r)
        ml_cls = "bit" if ml == "bit-identical" else "mono"
        ok_cls = "ok" if r.ok else "fail"
        ok_txt = "yes" if r.ok else "no"
        lines.append(
            "<tr>"
            f"<td><code>{r.feature}</code></td>"
            f"<td class='mono'>{r.legacy}</td>"
            f"<td class='mono'>{_fmt_delta(r.max_abs_delta)}</td>"
            f"<td class='{ml_cls}'>{ml}</td>"
            f"<td class='{ok_cls}'>{ok_txt}</td>"
            "</tr>"
        )
    lines.extend(
        [
            "</tbody></table>",
            "<p class='meta'>Source: <code>inspiration/r.diag/docs/Mojo_vs_rdiag.md</code>. "
            "Regenerate: <code>pixi run scorecard</code>.</p>",
            "</body></html>",
        ]
    )
    dest = out / "index.html"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_speedups_html(out: Path, rows: list[Row], meta: dict[str, str]) -> Path:
    wall = [(r.feature, r.speedup_wall) for r in rows if r.speedup_wall is not None]
    kernel = [(r.feature, r.speedup_kernel) for r in rows if r.speedup_kernel is not None]
    io_bound = [r.feature for r in rows if r.kernel_io_bound]
    no_wall = [r.feature for r in rows if r.speedup_wall is None]

    host = meta.get("host", "?")
    lines = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'><title>boreal-stat scorecard — speedups</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>boreal-stat scorecard — speedups</h1>",
        "<p class='meta'><a href='index.html'>← validations</a></p>",
        "<p class='meta'>Vs classic <code>r.diag</code> on host <code>"
        f"{host}</code>. "
        "<strong>Speedup wall</strong> = <code>r.diag_wall / mojo_kernel</code> "
        "(replace-CLI claim). "
        "<strong>Speedup kernel</strong> = <code>max(0, wall − rcopy_io) / mojo_kernel</code>. "
        "Same buckets as boreal-postproc <code>SPEEDUPS.md</code>.</p>",
        "<h2>Speedup wall</h2>",
    ]
    for title, subtitle, bucket in _bucket_rows([(n, float(s)) for n, s in wall]):
        lines.append(f"<h3>{title} — {subtitle}</h3>")
        if not bucket:
            lines.append("<p class='empty'>_none_</p>")
            continue
        lines.append("<ul>")
        for name, s in bucket:
            r = next(x for x in rows if x.feature == name)
            tw = f"{r.wall_s:.4g}s" if r.wall_s is not None else "?"
            tk = f"{r.mojo_kernel_s:.4g}s" if r.mojo_kernel_s is not None else "?"
            lines.append(
                f"<li><strong>{name}</strong> — {s:.3g}x <span class='mono'>(wall={tw}, mojo_k={tk})</span></li>"
            )
        lines.append("</ul>")

    lines.append("<h2>Speedup kernel</h2>")
    lines.append(
        "<p class='meta'>Approximate Fortran compute vs Mojo after subtracting "
        "<code>rcopy</code> I/O baseline. I/O-dominated fixtures are listed separately "
        "(not scored as 0×).</p>"
    )
    for title, subtitle, bucket in _bucket_rows([(n, float(s)) for n, s in kernel]):
        lines.append(f"<h3>{title} — {subtitle}</h3>")
        if not bucket:
            lines.append("<p class='empty'>_none_</p>")
            continue
        lines.append("<ul>")
        for name, s in bucket:
            r = next(x for x in rows if x.feature == name)
            tc = f"{r.compute_s:.4g}s" if r.compute_s is not None else "?"
            tk = f"{r.mojo_kernel_s:.4g}s" if r.mojo_kernel_s is not None else "?"
            lines.append(
                f"<li><strong>{name}</strong> — {s:.3g}x <span class='mono'>(compute≈={tc}, mojo_k={tk})</span></li>"
            )
        lines.append("</ul>")

    lines.append("<h2>Kernel n/a (I/O-bound)</h2>")
    if not io_bound:
        lines.append("<p class='empty'>_none_</p>")
    else:
        lines.append("<ul>")
        for name in io_bound:
            lines.append(f"<li><code>{name}</code></li>")
        lines.append("</ul>")

    if no_wall:
        lines.append("<h2>Untimed wall</h2>")
        lines.append("<ul>")
        for name in no_wall:
            lines.append(f"<li><code>{name}</code></li>")
        lines.append("</ul>")

    lines.extend(
        [
            "<p class='meta'>Source: <code>inspiration/r.diag/docs/Mojo_vs_rdiag.md</code>. "
            "Regenerate: <code>pixi run scorecard</code>.</p>",
            "</body></html>",
        ]
    )
    dest = out / "speedups.html"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_scoreboard_md(docs: Path, rows: list[Row], meta: dict[str, str]) -> Path:
    n_ok = sum(1 for r in rows if r.ok)
    n_bit = sum(1 for r in rows if r.max_abs_delta == 0.0)
    lines = [
        "# boreal-stat parity and speed scoreboard",
        "",
        "Mojo kernels in `boreal.stat.rdiag` vs classic **`r.diag`** (Fortran/C).",
        "Source ledger: [`inspiration/r.diag/docs/Mojo_vs_rdiag.md`](../inspiration/r.diag/docs/Mojo_vs_rdiag.md).",
        "",
        f"- **Host:** `{meta.get('host', '?')}`",
        f"- **Parity gate:** `{meta.get('parity', f'rtol={RTOL} atol={ATOL}')}`",
        f"- **OK:** {n_ok}/{len(rows)} · **bit-identical** (`max|Δ|=0`): {n_bit}",
        "",
        "Tolerances: [TOLERANCES.md](TOLERANCES.md). Speed buckets: [SPEEDUPS.md](SPEEDUPS.md).",
        "Regenerate: `pixi run scorecard`.",
        "",
        "| Op | Legacy | max\\|Δ\\| | Match | Speedup wall | Speedup kernel | OK |",
        "|----|--------|---------|-------|-------------:|---------------:|:--:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.feature}` | `{r.legacy}` | {_fmt_delta(r.max_abs_delta)} | "
            f"{match_label(r)} | {_fmt_speed(r.speedup_wall)} | "
            f"{_fmt_speed(r.speedup_kernel, io_bound=r.kernel_io_bound)} | "
            f"{'yes' if r.ok else 'no'} |"
        )
    lines.append("")
    dest = docs / "SCOREBOARD.md"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_speedups_md(docs: Path, rows: list[Row]) -> Path:
    wall = [(r.feature, float(r.speedup_wall)) for r in rows if r.speedup_wall is not None]
    kernel = [(r.feature, float(r.speedup_kernel)) for r in rows if r.speedup_kernel is not None]
    lines = [
        "# boreal-stat speedups vs classic `r.diag`",
        "",
        "**Speedup wall** = `r.diag_wall / mojo_kernel`. **Speedup kernel** = `max(0, wall − rcopy_io) / mojo_kernel`.",
        "",
        "Buckets match boreal-postproc `SPEEDUPS.md`. Regenerate: `pixi run scorecard`.",
        "",
        "## Speedup wall",
        "",
    ]
    for title, subtitle, bucket in _bucket_rows(wall):
        lines.append(f"### {title} — {subtitle}")
        lines.append("")
        if not bucket:
            lines.append("_none_")
        else:
            for name, s in bucket:
                lines.append(f"- `{name}` — **{s:.3g}×**")
        lines.append("")

    lines.append("## Speedup kernel")
    lines.append("")
    for title, subtitle, bucket in _bucket_rows(kernel):
        lines.append(f"### {title} — {subtitle}")
        lines.append("")
        if not bucket:
            lines.append("_none_")
        else:
            for name, s in bucket:
                lines.append(f"- `{name}` — **{s:.3g}×**")
        lines.append("")

    io_bound = [r.feature for r in rows if r.kernel_io_bound]
    lines.append("## Kernel n/a (I/O-bound)")
    lines.append("")
    if not io_bound:
        lines.append("_none_")
    else:
        for name in io_bound:
            lines.append(f"- `{name}`")
    lines.append("")

    dest = docs / "SPEEDUPS.md"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_tolerances_md(docs: Path, meta: dict[str, str]) -> Path:
    lines = [
        "# boreal-stat numerical tolerances",
        "",
        "Policy for Mojo / NumPy vs classic `r.diag` and unit parity.",
        "",
        "## Classic bench (scoreboard)",
        "",
        f"- Gate recorded in ledger: `{meta.get('parity', f'rtol={RTOL} atol={ATOL}')}`",
        f"- Defaults used by scorecard writer: `rtol={RTOL:g}`, `atol={ATOL:g}`",
        "- Pass bar is **tolerant allclose** on decoded float fields, not bitwise equality",
        "- **bit-identical** in the scorecard means measured `max|Δ| = 0` (still OK under the gate)",
        "",
        "## Unit / Mojo-only parity",
        "",
        "- Inspiration helpers default: `rtol=1e-12`, `atol=1e-12`",
        "",
        "## Pair / fstcomp metrics (`boreal.stat.pair_stats`)",
        "",
        "- Typical fstcomp-style thresholds: `e_max=1e-4`, `|c_cor−1|` via `e_c_cor=1e-5`",
        "",
        "Regenerate scorecard pages: `pixi run scorecard`.",
        "",
    ]
    dest = docs / "TOLERANCES.md"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        type=Path,
        default=DEFAULT_SRC,
        help="Mojo_vs_rdiag.md path",
    )
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="HTML output dir")
    ap.add_argument("--docs", type=Path, default=DOCS_DIR, help="Markdown docs dir")
    args = ap.parse_args(argv)

    if not args.src.is_file():
        print(f"error: missing source {args.src}", file=__import__("sys").stderr)
        return 1

    text = args.src.read_text(encoding="utf-8")
    rows = parse_results_table(text)
    meta = parse_meta(text)

    args.out.mkdir(parents=True, exist_ok=True)
    args.docs.mkdir(parents=True, exist_ok=True)

    idx = write_index_html(args.out, rows, meta)
    spd = write_speedups_html(args.out, rows, meta)
    sb = write_scoreboard_md(args.docs, rows, meta)
    su = write_speedups_md(args.docs, rows)
    tol = write_tolerances_md(args.docs, meta)

    print(f"wrote {idx} ({len(rows)} ops)")
    print(f"wrote {spd}")
    print(f"wrote {sb}")
    print(f"wrote {su}")
    print(f"wrote {tol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
