#!/usr/bin/env python3
"""Generate Extended Data Figure 1e secondary-structure composition and 0.1-bin mean delta-TM grid.

Protocol:
  - Compute simplified DSSP (`mdtraj.compute_dssp(..., simplified=True)`) on each
    native reference PDB to get per-target alpha-helix (`H`) and beta-strand (`E`)
    residue fractions.
  - Bin EF-Low640 targets on a 0.1 x 0.1 (strand, helix) grid (`np.histogram2d`)
    and compute target count `n` and `mean_delta_tm` per occupied bin.

Outputs:
  - e_per_target_sse.tsv
  - e_sse_bins.tsv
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


def _resolve_native_pdb(native_dir: Path, tid: str) -> Path:
    cands = [tid]
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        cands.extend([f"{pdb.lower()}_{chain}", f"{pdb.upper()}_{chain}"])
    for cand in cands:
        p = native_dir / f"{cand}.pdb"
        if p.is_file():
            return p
    return native_dir / f"{tid}.pdb"


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compute_bins(rows: list[dict]) -> list[dict]:
    import numpy as np

    strand = np.array([float(r["strand"]) for r in rows], dtype=float)
    helix = np.array([float(r["helix"]) for r in rows], dtype=float)
    delta_col = "delta_tm" if "delta_tm" in rows[0] else "delta"
    delta = np.array([float(r[delta_col]) for r in rows], dtype=float)

    upper = max(0.8, float(np.ceil(max(strand.max(), helix.max()) * 10.0) / 10.0))
    edges = np.arange(0.0, upper + 0.05, 0.1)
    counts, _, _ = np.histogram2d(strand, helix, bins=[edges, edges])
    sums, _, _ = np.histogram2d(strand, helix, bins=[edges, edges], weights=delta)
    if int(counts.sum()) != len(rows):
        raise ValueError(f"SSE histogram dropped targets: {int(counts.sum())} != {len(rows)}")

    bin_rows: list[dict] = []
    for x in range(len(edges) - 1):
        for y in range(len(edges) - 1):
            n = int(counts[x, y])
            if n > 0:
                bin_rows.append(
                    {
                        "strand_lower": round(float(edges[x]), 6),
                        "helix_lower": round(float(edges[y]), 6),
                        "n": n,
                        "mean_delta_tm": float(sums[x, y] / n),
                    }
                )
    return bin_rows


def cmd_run(args: argparse.Namespace) -> None:
    import mdtraj as md
    import numpy as np

    targets = read_tsv(args.targets_tsv)
    sse_rows: list[dict] = []
    for row in targets:
        tid = row.get("id") or row.get("target_id") or f"{row['pdb_id']}_{row['chain_id']}"
        pdb_path = Path(row["reference_pdb"]) if row.get("reference_pdb") else _resolve_native_pdb(args.native_dir, tid)
        traj = md.load(str(pdb_path))
        ss = md.compute_dssp(traj, simplified=True)[0]
        helix = float(np.mean(ss == "H"))
        strand = float(np.mean(ss == "E"))
        default_tm = float(row.get("default_tm") or row["esmfold_tm_score"])
        prime_tm = float(row.get("prime_tm") or row["esmprime_tm_score"])
        delta_tm = prime_tm - default_tm
        sse_rows.append(
            {
                "id": tid,
                "date_group": row.get("date_group", ""),
                "default_tm": default_tm,
                "prime_tm": prime_tm,
                "delta_tm": delta_tm,
                "helix": helix,
                "strand": strand,
            }
        )

    bin_rows = compute_bins(sse_rows)
    write_tsv(args.output_dir / "e_per_target_sse.tsv", sse_rows)
    write_tsv(args.output_dir / "e_sse_bins.tsv", bin_rows)
    print(json.dumps({"targets": len(sse_rows), "occupied_bins": len(bin_rows)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-tsv", type=Path, required=True, help="Figure 1 bcd_targets.tsv or Supplementary Data 1 CSV.")
    parser.add_argument("--native-dir", type=Path, required=True, help="Directory containing <target_id>.pdb.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
