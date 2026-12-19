#!/usr/bin/env python3
"""Generate Figure 1b-d EF-Low640 scores and pre/post-CATH v4.3.0 outcome counts.

Runs root `esmprime.py` (Default ESMFold and ESMPrime) and scores predictions
against native references with USalign max-TM.

Outputs:
  - bcd_targets.tsv: per-target Default ESMFold and ESMPrime TM-scores, delta_tm,
    and optional pre/post-CATH v4.3.0 release-date split (cutoff 2019-07-01).
  - d_outcome_counts.tsv: rescued/degraded/other counts and percentages per split
    (written when --metadata provides initial_release_date or date_group).
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

CATH_V43_CUTOFF = date(2019, 7, 1)
TM_RE = re.compile(r"TM-score=\s*([0-9.]+)")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(chunks)))
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def usalign_max_tm(prediction: Path, native: Path, usalign_bin: str) -> Decimal:
    """Return max(TM1, TM2) from `USalign prediction native -mol prot`."""
    proc = subprocess.run(
        [usalign_bin, str(prediction), str(native), "-mol", "prot"],
        check=True,
        capture_output=True,
        text=True,
    )
    scores = [Decimal(m.group(1)) for m in TM_RE.finditer(proc.stdout)]
    if len(scores) < 2:
        raise RuntimeError(f"Expected >=2 TM-scores from USalign for {prediction.name}; got {scores}")
    return max(scores[0], scores[1])


def classify_outcome(default_tm: Decimal, prime_tm: Decimal) -> str:
    delta = prime_tm - default_tm
    if delta > Decimal("0.1") and prime_tm > Decimal("0.5"):
        return "rescued"
    if delta < Decimal("-0.1"):
        return "degraded"
    if delta > Decimal("0.1"):
        return "improved-but-not-rescued"
    return "little-no-change"


def summarize_targets(rows: list[dict], cutoff: date = CATH_V43_CUTOFF) -> tuple[list[dict], dict]:
    overall = {"rescued": 0, "degraded": 0, "improved-but-not-rescued": 0, "little-no-change": 0}
    grouped: dict[str, list[str]] = {"pre": [], "post": []}
    for row in rows:
        x = Decimal(str(row["default_tm"]))
        y = Decimal(str(row["prime_tm"]))
        outcome = classify_outcome(x, y)
        overall[outcome] += 1
        group = row.get("date_group") or ""
        if not group and row.get("initial_release_date"):
            group = "pre" if date.fromisoformat(row["initial_release_date"]) <= cutoff else "post"
        if group:
            if group not in grouped:
                raise ValueError(f"Unexpected date_group={group!r} for target {row.get('target_id')}")
            grouped[group].append(outcome)

    counts_rows: list[dict] = []
    if any(grouped.values()):
        for group in ("pre", "post"):
            outcomes = grouped[group]
            n = len(outcomes)
            rescued = sum(o == "rescued" for o in outcomes)
            degraded = sum(o == "degraded" for o in outcomes)
            counts_rows.append(
                {
                    "date_group": group,
                    "n": n,
                    "rescued": rescued,
                    "degraded": degraded,
                    "rescued_percent": (100.0 * rescued / n) if n else 0.0,
                    "degraded_percent": (100.0 * degraded / n) if n else 0.0,
                    "other": n - rescued - degraded,
                }
            )
    return counts_rows, overall


def _norm_tid(tid: str) -> str:
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        return f"{pdb.lower()}_{chain}"
    return tid.lower()


def _resolve_native_pdb(native_dir: Path, tid: str) -> Path:
    for cand in (tid, _norm_tid(tid), tid.upper()):
        p = native_dir / f"{cand}.pdb"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing native PDB for {tid} in {native_dir}")


def cmd_predict_and_score(args: argparse.Namespace) -> None:
    usalign_bin = args.usalign or shutil.which("USalign") or shutil.which("usalign")
    if not usalign_bin:
        raise FileNotFoundError("USalign executable not found; pass --usalign PATH.")

    esmprime_script = args.esmprime_script.resolve()
    if not esmprime_script.is_file():
        raise FileNotFoundError(f"esmprime.py not found at {esmprime_script}")

    records = read_fasta(args.fasta)
    meta_by_id: dict[str, dict] = {}
    if args.metadata:
        delim = "," if args.metadata.suffix == ".csv" else "\t"
        with args.metadata.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter=delim):
                tid = row.get("target_id") or f"{row['pdb_id']}_{row['chain_id']}"
                meta_by_id[tid] = row
                meta_by_id[_norm_tid(tid)] = row

    cutoff = date.fromisoformat(args.cutoff_date)
    pred_default_dir = args.output_dir / "predictions_default"
    pred_prime_dir = args.output_dir / "predictions_esmprime"
    tmp_fasta_dir = args.output_dir / "single_fastas"
    for d in (pred_default_dir, pred_prime_dir, tmp_fasta_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for target_id, seq in records:
        native_pdb = _resolve_native_pdb(args.native_dir, target_id)

        single_fa = tmp_fasta_dir / f"{target_id}.fasta"
        single_fa.write_text(f">{target_id}\n{seq}\n")

        default_pdb = pred_default_dir / f"{target_id}.pdb"
        prime_pdb = pred_prime_dir / f"{target_id}.pdb"

        for out_pdb, adapter in ((default_pdb, None), (prime_pdb, args.adapter)):
            if out_pdb.is_file() and not args.overwrite:
                continue
            cmd = [sys.executable, str(esmprime_script), str(single_fa), str(out_pdb)]
            if adapter is not None:
                cmd += ["--adapter", str(adapter)]
            if args.paper_mode:
                cmd += ["--paper", args.paper_mode]
            subprocess.run(cmd, check=True)

        default_tm = usalign_max_tm(default_pdb, native_pdb, usalign_bin)
        prime_tm = usalign_max_tm(prime_pdb, native_pdb, usalign_bin)
        delta_tm = prime_tm - default_tm

        meta = meta_by_id.get(target_id) or meta_by_id.get(_norm_tid(target_id), {})
        release_date = meta.get("initial_release_date", "")
        date_group = meta.get("date_group", "")
        if not date_group and release_date:
            date_group = "pre" if date.fromisoformat(release_date) <= cutoff else "post"

        rows.append(
            {
                "target_id": target_id,
                "pdb_id": meta.get("pdb_id", target_id.split("_", 1)[0].lower()),
                "source": meta.get("source", ""),
                "initial_release_date": release_date,
                "release_date_source": meta.get("release_date_source", ""),
                "date_group": date_group,
                "default_tm": str(default_tm),
                "prime_tm": str(prime_tm),
                "delta_tm": str(delta_tm),
                "sequence_sha1": hashlib.sha1(seq.encode("ascii")).hexdigest(),
            }
        )

    write_tsv(args.output_dir / "bcd_targets.tsv", rows)
    counts_rows, overall = summarize_targets(rows, cutoff=cutoff)
    if counts_rows:
        write_tsv(args.output_dir / "d_outcome_counts.tsv", counts_rows)
    print(json.dumps({"targets": len(rows), "overall_outcomes": overall, "split_counts": counts_rows}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True, help="Multi-record EF-Low640 target FASTA.")
    parser.add_argument("--native-dir", type=Path, required=True, help="Directory containing <target_id>.pdb references.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmprime.pt adapter weights.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for predictions and TSVs.")
    parser.add_argument("--metadata", type=Path, help="Optional TSV/CSV with target_id, initial_release_date, or date_group.")
    parser.add_argument("--esmprime-script", type=Path, default=Path(__file__).resolve().parents[2] / "esmprime.py")
    parser.add_argument("--paper-mode", choices=("ef-low640", "cameo", ""), default="ef-low640",
                        help="Pass --paper MODE to esmprime.py (default: ef-low640; '' for clean mode).")
    parser.add_argument("--usalign", help="Path to USalign executable (default: PATH lookup).")
    parser.add_argument("--cutoff-date", default=str(CATH_V43_CUTOFF), help="CATH v4.3.0 cutoff YYYY-MM-DD.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run inference even if PDB outputs exist.")
    args = parser.parse_args()
    cmd_predict_and_score(args)


if __name__ == "__main__":
    main()
