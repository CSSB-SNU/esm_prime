#!/usr/bin/env python3
"""Generate Extended Data Figure 3d whole-chain win counts by Chainsaw domain class.

Compares shared ESMPrime against 10-step Default + ProteinTTT using a strict
0.1 TM-score margin evaluated in integer units of 1e-5 (`abs(units) > 10000`),
stratified by Chainsaw domain count (`single` = 1 domain; `multi` >= 2 domains).

Outputs:
  - d_domain_assignments_and_wins.tsv
  - d_domain_win_bars.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_tsv(path: Path) -> list[dict]:
    delim = "," if path.suffix == ".csv" else "\t"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delim))


def _norm_tid(tid: str) -> str:
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        return f"{pdb.lower()}_{chain}"
    return tid.lower()


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classify_win(prime_tm: float, ttt10_tm: float) -> tuple[float, str]:
    units = int(round(prime_tm * 100000)) - int(round(ttt10_tm * 100000))
    diff = units / 100000.0
    if units > 10000:
        return diff, "ESMPrime"
    if units < -10000:
        return diff, "Default TTT 10 steps"
    return diff, "within_0.1"


def summarize_bars(rows: list[dict]) -> list[dict]:
    bars: list[dict] = []
    for dclass in ("single", "multi"):
        subset = [r for r in rows if r["domain_class"] == dclass and int(r.get("in_panel_d", 1)) == 1]
        n = len(subset)
        within = sum(r["whole_chain_win"] == "within_0.1" for r in subset)
        for method in ("ESMPrime", "Default TTT 10 steps"):
            wins = sum(r["whole_chain_win"] == method for r in subset)
            bars.append(
                {
                    "domain_class": dclass,
                    "method": method,
                    "wins": wins,
                    "targets_in_class": n,
                    "percent": (100.0 * wins / n) if n else 0.0,
                    "targets_within_0_1": within,
                }
            )
    return bars


def load_paired_scores(args: argparse.Namespace) -> list[dict]:
    if args.paired_scores_tsv:
        return read_tsv(args.paired_scores_tsv)
    if not (args.esmprime_tsv and args.default_ttt_tsv):
        raise ValueError("Provide either --paired-scores-tsv, or both --esmprime-tsv and --default-ttt-tsv.")
    ttt_by_id: dict[str, dict] = {}
    for row in read_tsv(args.default_ttt_tsv):
        tid = row.get("target_id") or f"{row['pdb_id']}_{row['chain_id']}"
        ttt_by_id[tid] = row
        ttt_by_id[_norm_tid(tid)] = row
    paired: list[dict] = []
    for row in read_tsv(args.esmprime_tsv):
        tid = row.get("target_id") or f"{row['pdb_id']}_{row['chain_id']}"
        ttt_row = ttt_by_id.get(tid) or ttt_by_id.get(_norm_tid(tid))
        if ttt_row is None:
            continue
        paired.append(
            {
                "target_id": tid,
                "prime_tm": row.get("prime_tm") or row["esmprime_tm_score"],
                "default_ttt10_tm": ttt_row.get("default_ttt10_tm") or ttt_row["steps10_tm"],
            }
        )
    return paired


def cmd_run(args: argparse.Namespace) -> None:
    scores = load_paired_scores(args)
    chainsaw: dict[str, dict] = {}
    for r in read_tsv(args.chainsaw_tsv):
        chainsaw[r["chain_id"]] = r
        chainsaw[_norm_tid(r["chain_id"])] = r

    out_rows: list[dict] = []
    for row in scores:
        tid = row["target_id"]
        prime_tm = float(row["prime_tm"])
        ttt10_tm = float(row["default_ttt10_tm"])
        diff, winner = classify_win(prime_tm, ttt10_tm)
        call = chainsaw.get(tid) or chainsaw.get(_norm_tid(tid))
        ndom = int(call["ndom"]) if call and call.get("ndom") not in ("", "NA", None) else 0
        if ndom == 1:
            dclass, in_panel = "single", 1
        elif ndom >= 2:
            dclass, in_panel = "multi", 1
        else:
            dclass, in_panel = ("uncalled" if call is not None else "missing"), 0
        out_rows.append(
            {
                "target_id": tid,
                "chainsaw_domain_count": ndom if call is not None else "",
                "domain_class": dclass,
                "in_panel_d": in_panel,
                "esmprime_tm": prime_tm,
                "default_ttt10_tm": ttt10_tm,
                "esmprime_minus_default_ttt10_tm": diff,
                "whole_chain_win": winner,
            }
        )

    out_rows.sort(key=lambda r: r["target_id"])
    bars = summarize_bars(out_rows)
    write_tsv(args.output_dir / "d_domain_assignments_and_wins.tsv", out_rows)
    write_tsv(args.output_dir / "d_domain_win_bars.tsv", bars)
    print(json.dumps({"targets": len(out_rows), "bars": bars}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chainsaw-tsv", type=Path, required=True, help="Chainsaw TSV with chain_id and ndom.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paired-scores-tsv", type=Path,
                        help="Combined TSV with target_id, prime_tm, default_ttt10_tm.")
    parser.add_argument("--esmprime-tsv", type=Path,
                        help="Figure 1 bcd_targets.tsv or Supplementary Data 1 CSV (pair with --default-ttt-tsv).")
    parser.add_argument("--default-ttt-tsv", type=Path,
                        help="ttt_scores.tsv from run_proteinttt_eval.py (pair with --esmprime-tsv).")
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
