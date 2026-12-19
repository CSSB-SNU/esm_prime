#!/usr/bin/env python3
"""Combine per-PR (25, 50, 75, 100) LigandMPNN outputs into 1,024-sequence target FASTAs (Figure 3).

Reads `<design_base>/<target>/pr_{25,50,75,100}/seqs/*.fa`, skips wildtype preamble
records (headers lacking `id=`), and writes `<design_base>/<target>/combined.fasta`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PR_LEVELS = (25, 50, 75, 100)


def parse_designed_records(fa_path: Path) -> list[tuple[str, str]]:
    """Return (header_line, seq_text) pairs, omitting wildtype preamble records lacking `id=`."""
    entries: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    with fa_path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None and "id=" in header:
                    entries.append((header, "".join(chunks)))
                header = line
                chunks = []
            else:
                chunks.append(line)
        if header is not None and "id=" in header:
            entries.append((header, "".join(chunks)))
    return entries


def combine_target(design_base: Path, target_id: str, check_only: bool = False) -> tuple[int, list[int]]:
    target_dir = design_base / target_id
    missing_prs: list[int] = []
    entries: list[tuple[str, str]] = []
    for pr in PR_LEVELS:
        pr_dir = target_dir / f"pr_{pr}" / "seqs"
        fa_files = sorted(pr_dir.glob("*.fa"))
        if not fa_files:
            missing_prs.append(pr)
            continue
        for fa in fa_files:
            entries.extend(parse_designed_records(fa))

    if missing_prs or check_only:
        return len(entries), missing_prs

    out_path = target_dir / "combined.fasta"
    with out_path.open("w") as fout:
        for header, seq in entries:
            fout.write(header)
            fout.write(seq)
            if seq and not seq.endswith("\n"):
                fout.write("\n")
    return len(entries), missing_prs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design-base", type=Path, required=True, help="Directory containing <target>/pr_{25,50,75,100}/seqs/.")
    parser.add_argument("--target-list", type=Path, required=True, help="Text file with one target ID per line.")
    parser.add_argument("--expected-count", type=int, default=1024)
    parser.add_argument("--check", action="store_true", help="Verify sequence counts without writing combined.fasta.")
    args = parser.parse_args()

    targets = [line.strip() for line in args.target_list.read_text().splitlines() if line.strip()]
    ok = 0
    wrong: list[tuple[str, int]] = []
    missing: list[tuple[str, list[int]]] = []
    for target in targets:
        count, miss = combine_target(args.design_base, target, check_only=args.check)
        if miss:
            missing.append((target, miss))
        elif count != args.expected_count:
            wrong.append((target, count))
        else:
            ok += 1

    print(f"Complete ({args.expected_count} seqs): {ok}/{len(targets)}")
    if wrong:
        print(f"Wrong count ({len(wrong)}): {wrong[:10]}")
    if missing:
        print(f"Missing PR directories ({len(missing)}): {missing[:10]}")


if __name__ == "__main__":
    main()
