#!/usr/bin/env python3
"""Compute Figure 2a-b natural & combined MMseqs2 Neff80 tables from direct qcov>=0.8 alignments.

Reads a panel TSV/CSV (e.g. Supplementary Data 1 CSV or a custom panel TSV),
query FASTA, natural.alignments.tsv.gz, and designed.alignments.tsv.gz,
projects hits onto query coordinates, calls compiled `neff80`, and writes:
  - ab_mmseqs_neff_per_target.tsv
  - ab_mmseqs_neff_group_summary.tsv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile


def read_tsv(path: Path) -> list[dict]:
    delim = "," if path.suffix == ".csv" else "\t"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delim))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(chunks)
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if name is not None:
        seqs[name] = "".join(chunks)
    return seqs


def project_direct_hit(fields: list[str], query_seq: str) -> str | None:
    """Project a single direct qcov>=0.8 MMseqs2 hit onto query coordinates."""
    _, _, evalue, _bits, qs, qe, ts, te, qaln, taln, qcov = fields
    if float(evalue) > 1e-10:
        return None
    if float(qcov) < 0.8:
        return None
    q0, q1 = int(qs) - 1, int(qe)
    t0, t1 = int(ts) - 1, int(te)
    if not (0 <= q0 < q1 <= len(query_seq) and 0 <= t0 < t1):
        raise ValueError(f"Out-of-bounds coordinates: q={q0}..{q1}, t={t0}..{t1}")
    if len(qaln) != len(taln) or qaln.replace("-", "") != query_seq[q0:q1]:
        raise ValueError("Aligned query substring does not match query sequence")
    residues = taln if "-" not in qaln else "".join(b for a, b in zip(qaln, taln) if a != "-")
    return "-" * q0 + residues + "-" * (len(query_seq) - q1)


def stream_by_query(alignments_gz: Path, seqs: dict[str, str]):
    with gzip.open(alignments_gz, "rt") as handle:
        for query_id, group in itertools.groupby(csv.reader(handle, delimiter="\t"), key=lambda r: r[0]):
            if query_id not in seqs:
                continue
            seq = seqs[query_id]
            msa = {seq}
            for _, rows in itertools.groupby(group, key=lambda r: r[1]):
                row_list = list(rows)
                if len(row_list) != 1:
                    raise ValueError(f"Expected 1 alignment per (query, target) in direct mode; got {len(row_list)}")
                projected = project_direct_hit(row_list[0], seq)
                if projected is not None:
                    msa.add(projected)
            yield query_id, msa


def exact_neff80(natural: set[str], designed: set[str], neff_bin: Path, threads: int, workdir: Path) -> dict[str, float]:
    unique = sorted(natural | designed)
    tagged = workdir / "membership.tsv"
    with tagged.open("w") as handle:
        for row in unique:
            mask = int(row in natural) + 2 * int(row in designed)
            handle.write(f"{mask}\t{row}\n")
    counts_tsv = workdir / "counts.tsv"
    with counts_tsv.open("w") as out:
        subprocess.run([str(neff_bin), str(tagged), str(threads)], stdout=out, check=True)
    counts = read_tsv(counts_tsv)
    if len(counts) != len(unique):
        raise RuntimeError(f"neff80 returned {len(counts)} rows for {len(unique)} inputs")
    return {
        arm: math.fsum(1.0 / int(r[arm]) for r in counts if int(r[arm]) > 0)
        for arm in ("natural", "combined")
    }


def summarize_per_target(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    for group in sorted({r["group"] for r in rows}):
        members = [r for r in rows if r["group"] == group]
        nat_med = statistics.median(float(r["mmseqs_natural_neff"]) for r in members)
        comb_med = statistics.median(float(r["mmseqs_combined_neff"]) for r in members)
        summary.append(
            {
                "group": group,
                "n": len(members),
                "mmseqs_natural_neff_median": nat_med,
                "mmseqs_combined_neff_median": comb_med,
                "mmseqs_ratio_of_medians": comb_med / nat_med,
            }
        )
    return summary


def resolve_query_id(tid: str, seqs: dict[str, str]) -> str | None:
    if tid in seqs:
        return tid
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        for cand in (f"{pdb.upper()}_{chain}", f"{pdb.lower()}_{chain}"):
            if cand in seqs:
                return cand
    return None


def cmd_score(args: argparse.Namespace) -> None:
    raw_cohort = read_tsv(args.panel_tsv)
    seqs = read_fasta(args.query_fasta)
    cohort: list[dict] = []
    for r in raw_cohort:
        if not args.all_rows and "neff_natural" in r and r["neff_natural"] in ("", "NA"):
            continue
        tid = r.get("target_id") or f"{r['pdb_id']}_{r['chain_id']}"
        qid = resolve_query_id(r.get("query") or tid, seqs)
        if qid is None:
            continue
        grp = (r.get("group") or r.get("prediction_outcome") or "all").replace("-", "_")
        cohort.append({"target_id": tid, "query": qid, "group": grp})

    cohort_seqs = {r["query"]: seqs[r["query"]] for r in cohort}
    streams = {
        "natural": stream_by_query(args.natural_alignments, cohort_seqs),
        "designed": stream_by_query(args.designed_alignments, cohort_seqs),
    }
    heads = {arm: next(it, None) for arm, it in streams.items()}

    per_target: list[dict] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for row in sorted(cohort, key=lambda r: r["query"]):
            qid = row["query"]
            seq = seqs[qid]
            sets: dict[str, set[str]] = {}
            for arm in ("natural", "designed"):
                head = heads[arm]
                while head is not None and head[0] < qid:
                    head = next(streams[arm], None)
                heads[arm] = head
                if head is not None and head[0] == qid:
                    sets[arm] = head[1]
                    heads[arm] = next(streams[arm], None)
                else:
                    sets[arm] = {seq}

            combined = sets["natural"] | sets["designed"]
            neff = exact_neff80(sets["natural"], sets["designed"], args.neff_bin, args.threads, tmp)
            per_target.append(
                {
                    "target_id": row["target_id"],
                    "group": row["group"],
                    "mmseqs_natural_depth": len(sets["natural"]),
                    "mmseqs_combined_depth": len(combined),
                    "mmseqs_natural_neff": neff["natural"],
                    "mmseqs_combined_neff": neff["combined"],
                }
            )

    summary = summarize_per_target(per_target)
    write_tsv(args.output_dir / "ab_mmseqs_neff_per_target.tsv", per_target)
    write_tsv(args.output_dir / "ab_mmseqs_neff_group_summary.tsv", summary)
    print(json.dumps({"targets": len(per_target), "summary": summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-tsv", type=Path, required=True, help="Panel TSV or Supplementary Data 1 CSV.")
    parser.add_argument("--query-fasta", type=Path, required=True, help="Query FASTA matching panel IDs.")
    parser.add_argument("--natural-alignments", type=Path, required=True, help="Sorted natural.alignments.tsv.gz.")
    parser.add_argument("--designed-alignments", type=Path, required=True, help="Sorted designed.alignments.tsv.gz.")
    parser.add_argument("--neff-bin", type=Path, required=True, help="Path to compiled neff80 binary.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--threads", type=int, default=8, help="OpenMP threads for neff80.")
    parser.add_argument("--all-rows", action="store_true",
                        help="Score all rows even if Supplementary Data 1 has neff_natural=NA.")
    args = parser.parse_args()
    cmd_score(args)


if __name__ == "__main__":
    main()
