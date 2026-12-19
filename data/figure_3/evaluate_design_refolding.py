#!/usr/bin/env python3
"""Generate Figure 3a individual-design refolding scores with Default ESMFold.

Protocol:
  - For each target, draw `--designs-per-pr` designed sequences per redesign level
    (PR25, PR50, PR75, PR100; default 4 per level = 16 designs/target).
  - Predict each design's structure with Default ESMFold (via root `esmprime.py`)
    and compute USalign max-TM to the native seed structure (`tm_to_seed`).

Outputs:
  - a_refolded_designs.tsv (sample_id, target, pr, tm_to_seed)
  - b_design_refolding_medians.tsv (draw_order, target, median_design_tm_to_seed)
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys

PR_LEVELS = (25, 50, 75, 100)
TM_RE = re.compile(r"TM-score=\s*([0-9.]+)")


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_designed_records(fa_path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    with fa_path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None and "id=" in header:
                    records.append((header, "".join(chunks).strip()))
                header = line.strip()
                chunks = []
            else:
                chunks.append(line.strip())
        if header is not None and "id=" in header:
            records.append((header, "".join(chunks).strip()))
    return records


def usalign_max_tm(prediction: Path, native: Path, usalign_bin: str) -> float:
    proc = subprocess.run(
        [usalign_bin, str(prediction), str(native), "-mol", "prot"],
        check=True,
        capture_output=True,
        text=True,
    )
    scores = [Decimal(m.group(1)) for m in TM_RE.finditer(proc.stdout)]
    if len(scores) < 2:
        raise RuntimeError(f"USalign returned <2 TM-scores for {prediction}")
    return float(max(scores[0], scores[1]))


def cmd_run(args: argparse.Namespace) -> None:
    usalign_bin = args.usalign or shutil.which("USalign") or shutil.which("usalign")
    if not usalign_bin:
        raise FileNotFoundError("USalign executable not found; pass --usalign PATH.")

    targets = [line.strip() for line in args.target_list.read_text().splitlines() if line.strip()]
    rng = random.Random(args.seed)

    pred_dir = args.output_dir / "refolded_pdbs"
    fa_dir = args.output_dir / "design_fastas"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fa_dir.mkdir(parents=True, exist_ok=True)

    design_rows: list[dict] = []
    by_target: dict[str, list[float]] = {t: [] for t in targets}

    for target in targets:
        native_pdb = args.native_dir / f"{target}.pdb"
        if not native_pdb.is_file() and "_" in target:
            pdb, chain = target.split("_", 1)
            alt = args.native_dir / f"{pdb.lower()}_{chain}.pdb"
            if alt.is_file():
                native_pdb = alt
        for pr in PR_LEVELS:
            pr_files = sorted((args.design_base / target / f"pr_{pr}" / "seqs").glob("*.fa"))
            pool: list[tuple[str, str]] = []
            for pf in pr_files:
                pool.extend(parse_designed_records(pf))
            sampled = rng.sample(pool, args.designs_per_pr)
            for idx, (header, seq) in enumerate(sampled, start=1):
                match = re.search(r"id=(\d+)", header)
                design_id = int(match.group(1)) if match else idx
                sample_id = f"{target}__pr{pr:03d}__id{design_id:04d}"
                fa_path = fa_dir / f"{sample_id}.fasta"
                fa_path.write_text(f">{sample_id}\n{seq}\n")
                pdb_path = pred_dir / f"{sample_id}.pdb"
                if not pdb_path.is_file() or args.overwrite:
                    subprocess.run(
                        [sys.executable, str(args.esmprime_script), str(fa_path), str(pdb_path)],
                        check=True,
                    )
                tm = usalign_max_tm(pdb_path, native_pdb, usalign_bin)
                design_rows.append({"sample_id": sample_id, "target": target, "pr": pr, "tm_to_seed": tm})
                by_target[target].append(tm)

    target_rows = [
        {
            "draw_order": draw_order,
            "target": target,
            "median_design_tm_to_seed": statistics.median(by_target[target]),
        }
        for draw_order, target in enumerate(targets)
    ]

    write_tsv(args.output_dir / "a_refolded_designs.tsv", design_rows)
    write_tsv(args.output_dir / "b_design_refolding_medians.tsv", target_rows)
    summarize_design_rows(design_rows)


def summarize_design_rows(design_rows: list[dict]) -> dict:
    per_pr = {}
    for pr in PR_LEVELS:
        vals = [float(r["tm_to_seed"]) for r in design_rows if int(r["pr"]) == pr]
        per_pr[f"PR{pr}"] = {"n": len(vals), "median_tm_to_seed": statistics.median(vals) if vals else None}
    summary = {"total_designs": len(design_rows), "per_pr": per_pr}
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design-base", type=Path, required=True)
    parser.add_argument("--target-list", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--esmprime-script", type=Path, default=Path(__file__).resolve().parents[2] / "esmprime.py")
    parser.add_argument("--usalign")
    parser.add_argument("--designs-per-pr", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
