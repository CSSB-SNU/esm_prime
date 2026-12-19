#!/usr/bin/env python3
"""Generate Extended Data Figure 1b-d CATH topology representation and coverage tables.

Streams the clustered designed training FASTA, maps each record's source CATH
domain header to CATH class and topology using the CATH-B release domain list,
and computes topology abundance, per-class topology coverage, and top folds.

Outputs:
  - b_topology_abundances.tsv
  - c_topology_coverage_by_class.tsv
  - d_cath_folds.tsv (top-N topologies ranked by designed sequence share)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

CLASS_NAMES = {
    "1": "Mainly Alpha",
    "2": "Mainly Beta",
    "3": "Alpha Beta",
    "4": "Few Secondary Structures",
    "6": "Special/Other",
}


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_cath_release(path: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Read CATH-B release file (`domain version cath_code ...`) -> domain->code and class->set(topologies)."""
    domain_to_code: dict[str, str] = {}
    ref_topos_by_class: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            domain, _, cath_code = parts[:3]
            segs = cath_code.split(".")
            if len(segs) < 3:
                continue
            domain_to_code[domain] = cath_code
            ref_topos_by_class[segs[0]].add(".".join(segs[:3]))
    return domain_to_code, ref_topos_by_class


def count_source_domains(fasta_paths: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in fasta_paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.startswith(">"):
                    continue
                header = line[1:].strip()
                if not header:
                    continue
                domain = header.split(",", 1)[0].split()[0]
                counts[domain] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-fasta", type=Path, nargs="+", required=True,
                        help="One or more clustered representative FASTAs (.fasta or .fasta.gz).")
    parser.add_argument("--cath-release", type=Path, required=True,
                        help="CATH-B release file (e.g. cath-b-newest-latest-release.txt).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k-folds", type=int, default=8)
    args = parser.parse_args()

    domain_to_code, ref_topos_by_class = load_cath_release(args.cath_release)
    domain_counts = count_source_domains(args.training_fasta)

    topo_seq: Counter[str] = Counter()
    topo_domains: Counter[str] = Counter()
    rep_topos_by_class: dict[str, set[str]] = defaultdict(set)

    for domain, seq_count in domain_counts.items():
        code = domain_to_code.get(domain)
        if not code:
            continue
        segs = code.split(".")
        if len(segs) < 3:
            continue
        cls = segs[0]
        topo = ".".join(segs[:3])
        topo_seq[topo] += seq_count
        topo_domains[topo] += 1
        rep_topos_by_class[cls].add(topo)

    total_seq = sum(topo_seq.values())
    total_dom = sum(topo_domains.values())

    topo_rows: list[dict] = []
    for topo, seq_n in topo_seq.most_common():
        cls = topo.split(".")[0]
        dom_n = topo_domains[topo]
        frac_seq = seq_n / total_seq if total_seq else 0.0
        frac_dom = dom_n / total_dom if total_dom else 0.0
        topo_rows.append(
            {
                "topology": topo,
                "class_code": cls,
                "class_name": CLASS_NAMES.get(cls, "Other"),
                "sequence_representatives": seq_n,
                "unique_source_domains": dom_n,
                "fraction_sequence_representatives": round(frac_seq, 6),
                "fraction_unique_source_domains": round(frac_dom, 6),
                "source_domain_share_pct": 100.0 * frac_dom,
                "designed_sequence_share_pct": 100.0 * frac_seq,
            }
        )

    cov_rows: list[dict] = []
    tot_ref = tot_rep = 0
    for cls in sorted(ref_topos_by_class):
        n_ref = len(ref_topos_by_class[cls])
        n_rep = len(rep_topos_by_class.get(cls, set()))
        tot_ref += n_ref
        tot_rep += n_rep
        cov_rows.append(
            {
                "class_code": cls,
                "class_name": CLASS_NAMES.get(cls, "Other"),
                "reference_topologies": n_ref,
                "represented_topologies": n_rep,
                "coverage_pct": 100.0 * n_rep / n_ref if n_ref else 0.0,
            }
        )
    cov_rows.append(
        {
            "class_code": "all",
            "class_name": "All classes",
            "reference_topologies": tot_ref,
            "represented_topologies": tot_rep,
            "coverage_pct": 100.0 * tot_rep / tot_ref if tot_ref else 0.0,
        }
    )

    fold_rows = [
        {
            "code": r["topology"],
            "seed_domains": r["unique_source_domains"],
            "designed_sequences": r["sequence_representatives"],
            "seed_pct": r["source_domain_share_pct"],
            "designed_pct": r["designed_sequence_share_pct"],
            "sequence_to_seed_share_ratio": (
                r["designed_sequence_share_pct"] / r["source_domain_share_pct"]
                if r["source_domain_share_pct"] else 0.0
            ),
        }
        for r in topo_rows[: args.top_k_folds]
    ]

    write_tsv(args.output_dir / "b_topology_abundances.tsv", topo_rows)
    write_tsv(args.output_dir / "c_topology_coverage_by_class.tsv", cov_rows)
    write_tsv(args.output_dir / "d_cath_folds.tsv", fold_rows)
    print(json.dumps({"total_matched_sequences": total_seq, "represented_topologies": tot_rep, "reference_topologies": tot_ref}, indent=2))


if __name__ == "__main__":
    main()
