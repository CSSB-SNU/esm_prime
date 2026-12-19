#!/usr/bin/env python3
"""Compute Figure 3d MMseqs2 Neff80 comparing natural, natural+CATH, and natural+own-backbone oracle MSAs.

Uses the exact same direct qcov >= 0.80 MMseqs2 search settings as Figure 2a-b
(`-s 7.5 -e 1e-10 -a 1 --max-seqs 100000 --alt-ali 0 -c 0.8 --cov-mode 2`)
against each target's 1,024 own-backbone designs, then runs exact `neff80`.

Outputs:
  - d_mmseqs_oracle_neff_per_target.tsv
  - d_mmseqs_oracle_neff_summary.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figure_2"))
from compute_mmseqs_neff import exact_neff80, project_direct_hit, read_fasta, read_tsv, resolve_query_id, stream_by_query, write_tsv


def read_fasta_sequences(path: Path) -> list[str]:
    seqs: list[str] = []
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if chunks:
                    seqs.append("".join(chunks))
                    chunks = []
            else:
                chunks.append(line.strip())
        if chunks:
            seqs.append("".join(chunks))
    return seqs


def summarize_oracle_neff(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    for group in ("little_no_change", "degraded"):
        members = [r for r in rows if r["group"] == group]
        if not members:
            continue
        summary.append(
            {
                "group": group,
                "n": len(members),
                "natural_neff_median": statistics.median(float(r["natural_neff"]) for r in members),
                "natural_plus_cath_neff_median": statistics.median(float(r["natural_plus_cath_neff"]) for r in members),
                "natural_plus_oracle_neff_median": statistics.median(float(r["natural_plus_oracle_neff"]) for r in members),
            }
        )
    return summary


def _resolve_combined_fasta(design_base: Path, tid: str) -> Path:
    cands = [tid]
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        cands.extend([f"{pdb.lower()}_{chain}", f"{pdb.upper()}_{chain}"])
    for cand in cands:
        p = design_base / cand / "combined.fasta"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing combined.fasta for {tid} under {design_base}")


def cmd_run(args: argparse.Namespace) -> None:
    seqs = read_fasta(args.query_fasta)
    base_rows = []
    for r in read_tsv(args.fig2_neff_tsv):
        grp = (r.get("group") or r.get("prediction_outcome") or "").replace("-", "_")
        nat_v = r.get("mmseqs_natural_neff") or r.get("neff_natural") or ""
        cath_v = r.get("mmseqs_combined_neff") or r.get("neff_natural_plus_design") or ""
        if grp in ("little_no_change", "degraded") and nat_v not in ("", "NA") and cath_v not in ("", "NA"):
            tid = r.get("target_id") or f"{r['pdb_id']}_{r['chain_id']}"
            qid = resolve_query_id(tid, seqs)
            if qid is None:
                continue
            base_rows.append({
                "target_id": tid,
                "query": qid,
                "group": grp,
                "mmseqs_natural_neff": nat_v,
                "mmseqs_combined_neff": cath_v,
            })

    cohort_seqs = {r["query"]: seqs[r["query"]] for r in base_rows}
    natural_msas: dict[str, set[str]] = {r["target_id"]: {seqs[r["query"]]} for r in base_rows}
    qid_to_tid = {r["query"]: r["target_id"] for r in base_rows}
    for qid, msa in stream_by_query(args.natural_alignments, cohort_seqs):
        natural_msas[qid_to_tid[qid]] = msa

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        queries: dict[str, str] = {}
        offered: dict[str, int] = {}

        with (tmp / "queries.fa").open("w") as qf, (tmp / "oracles.fa").open("w") as df:
            for row in base_rows:
                tid = row["target_id"]
                query_seq = seqs[row["query"]]
                queries[tid] = query_seq

                designs = read_fasta_sequences(_resolve_combined_fasta(args.design_base, tid))
                offered[tid] = len(designs)
                qf.write(f">{tid}\n{query_seq}\n")
                for idx, seq in enumerate(designs):
                    df.write(f">{tid}__d{idx}\n{seq}\n")

        fields = "query,target,evalue,bits,qstart,qend,tstart,tend,qaln,taln,qcov"
        subprocess.run(
            [
                "mmseqs", "easy-search", "queries.fa", "oracles.fa", "matches.tsv", "mmseqs_tmp",
                "-s", "7.5", "-e", "1e-10", "-a", "1", "--max-seqs", "100000", "--alt-ali", "0",
                "-c", "0.8", "--cov-mode", "2", "--threads", str(args.threads), "--format-output", fields,
            ],
            cwd=tmp,
            check=True,
        )

        hits: dict[str, set[str]] = {tid: set() for tid in queries}
        passing: dict[str, set[str]] = {tid: set() for tid in queries}
        with (tmp / "matches.tsv").open() as handle:
            for fields_row in csv.reader(handle, delimiter="\t"):
                qid, subject = fields_row[:2]
                parent, _, idx = subject.rpartition("__d")
                if parent != qid:
                    continue
                projected = project_direct_hit(fields_row, queries[qid])
                if projected is not None:
                    passing[qid].add(idx)
                    hits[qid].add(projected)

        out_rows: list[dict] = []
        for row in base_rows:
            tid = row["target_id"]
            neff = exact_neff80(natural_msas[tid], hits[tid], args.neff_bin, args.threads, tmp)
            out_rows.append(
                {
                    "target_id": tid,
                    "group": row["group"],
                    "designs_offered": offered[tid],
                    "designs_passing": len(passing[tid]),
                    "natural_neff": float(row["mmseqs_natural_neff"]),
                    "natural_plus_cath_neff": float(row["mmseqs_combined_neff"]),
                    "natural_plus_oracle_neff": neff["combined"],
                }
            )

    summary = summarize_oracle_neff(out_rows)
    write_tsv(args.output_dir / "d_mmseqs_oracle_neff_per_target.tsv", out_rows)
    write_tsv(args.output_dir / "d_mmseqs_oracle_neff_summary.tsv", summary)
    print(json.dumps({"targets": len(out_rows), "summary": summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig2-neff-tsv", type=Path, required=True, help="Figure 2 ab_mmseqs_neff_per_target.tsv or Supplementary Data 1 CSV.")
    parser.add_argument("--query-fasta", type=Path, required=True, help="Query FASTA matching target IDs (e.g. EF-Low640.fasta).")
    parser.add_argument("--natural-alignments", type=Path, required=True, help="Sorted natural.alignments.tsv.gz from Figure 2 run_mmseqs_search.sh.")
    parser.add_argument("--design-base", type=Path, required=True, help="Directory with <target_id>/combined.fasta.")
    parser.add_argument("--neff-bin", type=Path, required=True, help="Compiled neff80 binary.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
