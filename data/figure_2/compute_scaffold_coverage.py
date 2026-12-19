#!/usr/bin/env python3
"""Compute Figure 2c CATH structural scaffold coverage via Chainsaw + Foldseek/TM-align.

Definition:
  - Segment each native target structure into domains with Chainsaw.
  - Search each domain against the CATH v4.3.0 scaffold Foldseek DB using
    TM-align realignment (`--alignment-type 1 --tmalign-fast 0 --tmscore-threshold 0.5
    --tmscore-threshold-mode 1 --exact-tmscore 1 --max-seqs 1000 -s 9.5`).
  - Take the union of target sequence residues aligned (non-gap to non-gap) to
    any qualifying scaffold hit (query-domain-normalized TM >= 0.5) across all domains.
  - Divide by the full native target sequence length (including unresolved and
    unassigned residues). Extensive scaffold coverage (`structural_match == 1`)
    is defined as `5 * aligned_target_residues >= 4 * sequence_length` (>= 80%).

Outputs:
  - c_scaffold_coverage_per_target.tsv
  - c_scaffold_coverage_summary.tsv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess

FOLDSEEK_FIELDS = [
    "query", "target", "qlen", "tlen", "qstart", "qend",
    "tstart", "tend", "qaln", "taln", "qtmscore", "ttmscore", "qcov", "tcov", "alnlen",
]
GROUP_ORDER = ("rescued", "little_no_change", "degraded", "well_predicted")


def read_tsv(path: Path) -> list[dict]:
    delim = "," if path.suffix == ".csv" else "\t"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delim))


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


def _norm_tid(tid: str) -> str:
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        return f"{pdb.lower()}_{chain}"
    return tid.lower()


def _resolve_native_pdb(pdb_dir: Path, tid: str) -> Path:
    cands = [tid]
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        cands.extend([f"{pdb.lower()}_{chain}", f"{pdb.upper()}_{chain}"])
    for cand in cands:
        p = pdb_dir / f"{cand}.pdb"
        if p.is_file():
            return p
    return pdb_dir / f"{tid}.pdb"


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aligned_query_positions(qaln: str, taln: str, qstart: int, qend: int, qlen: int) -> set[int]:
    """Return 1-based query domain residue indices paired with a non-gap target residue."""
    if len(qaln) != len(taln):
        raise ValueError("Unequal alignment row lengths")
    pos = qstart - 1
    covered: set[int] = set()
    for qa, ta in zip(qaln, taln):
        if qa != "-":
            pos += 1
            if ta != "-":
                covered.add(pos)
    if pos != qend or not (0 <= pos <= qlen):
        raise ValueError(f"Alignment coordinates disagree: pos={pos}, qend={qend}, qlen={qlen}")
    return covered


def coverage_call(positions: set[int], target_length: int) -> tuple[int, float, int]:
    """Exact integer arithmetic for >= 80% full-target coverage."""
    covered = len(positions)
    return covered, covered / target_length, int(5 * covered >= 4 * target_length)


def ca_residues(pdb_path: Path):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    model = next(PDBParser(QUIET=True).get_structure("query", str(pdb_path)).get_models())
    chains = [c for c in model if any("CA" in r for r in c)]
    if len(chains) != 1:
        raise ValueError(f"Expected single protein chain in {pdb_path}; found {len(chains)}")
    residues = [r for r in chains[0] if "CA" in r]
    sequence = "".join(seq1(r.resname, custom_map={"MSE": "M", "SEC": "U", "PYL": "O"}) for r in residues)
    return residues, sequence


def coordinate_to_target(target_sequence: str, coordinate_sequence: str) -> tuple[dict[int, int], float]:
    from Bio import Align

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.target_end_gap_score = 0
    aligner.query_end_gap_score = 0
    alignment = aligner.align(target_sequence, coordinate_sequence)[0]
    mapping: dict[int, int] = {}
    identical = 0
    for (ts, te), (cs, ce) in zip(*alignment.aligned):
        for tp, cp in zip(range(ts, te), range(cs, ce)):
            mapping[cp + 1] = tp + 1
            identical += int(target_sequence[tp] == coordinate_sequence[cp])
    return mapping, identical / len(coordinate_sequence)


def extract_domain_pdb(parent_residues, segments: list[tuple[int, int]], out_pdb: Path) -> list[int]:
    """Write renumbered domain PDB containing residues within `segments`; return 1-based parent indices."""
    from Bio.PDB import PDBIO, Structure, Model, Chain

    struct = Structure.Structure("dom")
    model = Model.Model(0)
    chain = Chain.Chain("A")
    model.add(chain)
    struct.add(model)

    parent_indices: list[int] = []
    new_idx = 0
    for i, res in enumerate(parent_residues, start=1):
        resnum = res.id[1]
        if any(start <= resnum <= end for start, end in segments):
            new_idx += 1
            copy_res = res.copy()
            copy_res.id = (" ", new_idx, " ")
            chain.add(copy_res)
            parent_indices.append(i)

    io = PDBIO()
    io.set_structure(struct)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(out_pdb))
    return parent_indices


def summarize_coverage(rows: list[dict]) -> list[dict]:
    groups = [g for g in GROUP_ORDER if any(r["group"] == g for r in rows)]
    groups += sorted({r["group"] for r in rows} - set(groups))
    summary: list[dict] = []
    for group in groups:
        members = [r for r in rows if r["group"] == group]
        hits = sum(int(r["structural_match"]) for r in members)
        summary.append(
            {
                "group": group,
                "n": len(members),
                "targets_covered": hits,
                "percentage": 100.0 * hits / len(members),
            }
        )
    return summary


def cmd_run(args: argparse.Namespace) -> None:
    foldseek_bin = args.foldseek or shutil.which("foldseek")
    if not foldseek_bin:
        raise FileNotFoundError("foldseek executable not found; pass --foldseek PATH.")

    raw_panel = read_tsv(args.panel_tsv)
    fasta_seqs: dict[str, str] = {}
    if args.fasta:
        for k, v in read_fasta(args.fasta).items():
            fasta_seqs[k] = v
            fasta_seqs[_norm_tid(k)] = v

    chainsaw_calls: dict[str, dict] = {}
    for r in read_tsv(args.chainsaw_tsv):
        chainsaw_calls[r["chain_id"]] = r
        chainsaw_calls[_norm_tid(r["chain_id"])] = r

    panel: list[dict] = []
    for row in raw_panel:
        if not args.all_rows and "cath_scaffold_coverage_fraction" in row and row["cath_scaffold_coverage_fraction"] in ("", "NA"):
            continue
        target = row.get("target_id") or f"{row['pdb_id']}_{row['chain_id']}"
        seq = row.get("sequence") or fasta_seqs.get(target) or fasta_seqs.get(_norm_tid(target))
        if not seq:
            raise KeyError(f"Missing sequence for {target}; pass --fasta or include a sequence column.")
        grp = (row.get("group") or row.get("prediction_outcome") or "all").replace("-", "_")
        panel.append(
            {
                "target_id": target,
                "group": grp,
                "sequence": seq,
                "sequence_length": row.get("sequence_length") or len(seq),
                "reference_pdb": row.get("reference_pdb", ""),
            }
        )

    query_dir = args.output_dir / "query_domains"
    query_dir.mkdir(parents=True, exist_ok=True)

    domain_maps: dict[str, dict] = {}
    called_counts: dict[str, int] = {}
    for row in panel:
        target = row["target_id"]
        seq = row["sequence"]
        ref_pdb = Path(row["reference_pdb"]) if row.get("reference_pdb") else _resolve_native_pdb(args.pdb_dir, target)
        call = chainsaw_calls.get(target) or chainsaw_calls.get(_norm_tid(target))
        if not call or not call.get("chopping") or call["chopping"] in ("NULL", "NA", ""):
            called_counts[target] = 0
            continue

        parent_residues, parent_seq = ca_residues(ref_pdb)
        parent_map, identity = coordinate_to_target(seq, parent_seq)
        if identity < 0.9:
            called_counts[target] = 0
            continue

        choppings = [c for c in call["chopping"].split(",") if c]
        called_counts[target] = len(choppings)
        for dom_idx, chop in enumerate(choppings, start=1):
            segments = [tuple(map(int, piece.split("-"))) for piece in chop.split("_")]
            dom_id = f"{target}__d{dom_idx:02d}"
            parent_indices = extract_domain_pdb(parent_residues, segments, query_dir / f"{dom_id}.pdb")
            domain_maps[dom_id] = {
                "target_id": target,
                "query_to_target": [parent_map.get(i, 0) for i in parent_indices],
            }

    hits_tsv = args.output_dir / "tmalign_hits.tsv"
    if not hits_tsv.is_file() or args.overwrite:
        cmd = [
            foldseek_bin, "easy-search", str(query_dir), str(args.cath_foldseek_db),
            str(hits_tsv), str(args.output_dir / "foldseek_tmp"),
            "--alignment-type", "1", "--tmalign-fast", "0", "--tmalign-hit-order", "1",
            "--format-output", ",".join(FOLDSEEK_FIELDS),
            "--max-seqs", "1000", "--max-accept", "1000", "--max-rejected", "1000",
            "-s", "9.5", "-c", "0", "--cov-mode", "2",
            "--tmscore-threshold", "0.5", "--tmscore-threshold-mode", "1",
            "--exact-tmscore", "1", "--threads", str(args.threads),
        ]
        subprocess.run(cmd, check=True)

    per_target_union: dict[str, set[int]] = defaultdict(set)
    with hits_tsv.open(newline="") as handle:
        for hit in csv.DictReader(handle, fieldnames=FOLDSEEK_FIELDS, delimiter="\t"):
            if float(hit["qtmscore"]) < 0.5:
                continue
            dom_id = Path(hit["query"]).stem
            mapping = domain_maps[dom_id]
            qpos = aligned_query_positions(
                hit["qaln"], hit["taln"], int(hit["qstart"]), int(hit["qend"]), int(hit["qlen"])
            )
            mapped = {mapping["query_to_target"][p - 1] for p in qpos}
            mapped.discard(0)
            per_target_union[mapping["target_id"]].update(mapped)

    per_target_rows: list[dict] = []
    for row in panel:
        target = row["target_id"]
        length = int(row.get("sequence_length") or len(row["sequence"]))
        count, fraction, matched = coverage_call(per_target_union[target], length)
        per_target_rows.append(
            {
                "target_id": target,
                "group": row["group"],
                "sequence_length": length,
                "called_domains": called_counts.get(target, 0),
                "aligned_target_residues": count,
                "full_target_coverage": fraction,
                "structural_match": matched,
            }
        )

    summary = summarize_coverage(per_target_rows)
    write_tsv(args.output_dir / "c_scaffold_coverage_per_target.tsv", per_target_rows)
    write_tsv(args.output_dir / "c_scaffold_coverage_summary.tsv", summary)
    print(json.dumps({"targets": len(per_target_rows), "summary": summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-tsv", type=Path, required=True,
                        help="Panel TSV or Supplementary Data 1 CSV.")
    parser.add_argument("--chainsaw-tsv", type=Path, required=True, help="Chainsaw output TSV with chain_id and chopping.")
    parser.add_argument("--cath-foldseek-db", type=Path, required=True, help="Foldseek DB of CATH v4.3.0 domain scaffolds.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, help="Target FASTA if panel table omits a sequence column (e.g. EF-Low640.fasta).")
    parser.add_argument("--pdb-dir", type=Path, help="Directory with <target_id>.pdb if reference_pdb column omitted.")
    parser.add_argument("--foldseek", help="Path to foldseek executable (default: PATH lookup).")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--all-rows", action="store_true",
                        help="Score all rows even if Supplementary Data 1 has cath_scaffold_coverage_fraction=NA.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
