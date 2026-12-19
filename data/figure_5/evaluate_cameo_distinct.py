#!/usr/bin/env python3
"""Generate Figure 5a CAMEO 809 distinct-sequence direct and pLDDT-selected scores.

Protocol:
  - Run Default ESMFold and ESMPrime (`esmprime.py --paper cameo`) on CAMEO monomers.
  - Score each prediction against its native reference with USalign max-TM (and
    extract mean atom-level pLDDT from the PDB B-factor column).
  - Deduplicate repeated experimental references sharing an identical `sequence_sha256`
    using the score-blind ordering `(week, pdb_id.lower(), target_id)` (first entry kept;
    yields 809 distinct sequences from 1,298 monomer entries).
  - Confidence selection: choose `prime10` iff `Decimal(prime10_mean_atom_plddt) >
    Decimal(default_mean_atom_plddt)`, else `default`.

Outputs:
  - a_cameo_distinct_sequences.tsv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

TM_RE = re.compile(r"TM-score=\s*([0-9.]+)")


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


def mean_atom_plddt(pdb_path: Path) -> float:
    """Mean B-factor across all ATOM records (ESMFold stores pLDDT in columns 61-66)."""
    vals: list[float] = []
    with pdb_path.open() as handle:
        for line in handle:
            if line.startswith("ATOM  "):
                vals.append(float(line[60:66]))
    if not vals:
        raise ValueError(f"No ATOM records in {pdb_path}")
    raw = statistics.mean(vals)
    return raw * 100.0 if raw <= 1.0 else raw


def usalign_max_tm(prediction: Path, native: Path, usalign_bin: str) -> Decimal:
    proc = subprocess.run(
        [usalign_bin, str(prediction), str(native), "-mol", "prot"],
        check=True,
        capture_output=True,
        text=True,
    )
    scores = [Decimal(m.group(1)) for m in TM_RE.finditer(proc.stdout)]
    if len(scores) < 2:
        raise RuntimeError(f"Expected >=2 TM-scores from USalign for {prediction}")
    return max(scores[0], scores[1])


def choose_model(default_plddt: str, prime_plddt: str) -> str:
    return "prime10" if Decimal(prime_plddt) > Decimal(default_plddt) else "default"


def summarize_cameo(rows: list[dict]) -> dict:
    summary = {}
    for mode in ("default", "direct", "plddt_selected"):
        rescued = degraded = 0
        tms: list[float] = []
        for r in rows:
            if mode == "default":
                tm = Decimal(r["default_tm"])
            elif mode == "direct":
                tm = Decimal(r["prime10_tm"])
            else:
                sel = choose_model(r["default_mean_atom_plddt"], r["prime10_mean_atom_plddt"])
                tm = Decimal(r[f"{sel}_tm"])
            delta = tm - Decimal(r["default_tm"])
            rescued += int(tm > Decimal("0.5") and delta > Decimal("0.1"))
            degraded += int(delta < Decimal("-0.1"))
            tms.append(float(tm))
        summary[mode] = {
            "n": len(rows),
            "mean_tm": statistics.mean(tms),
            "rescued": rescued,
            "degraded": degraded,
        }
    return summary


def deduplicate_distinct_sequences(catalog_rows: list[dict], score_by_id: dict[str, dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in catalog_rows:
        if row.get("esmfold_eligible", "True") != "True":
            continue
        seq_hash = row.get("sequence_sha256") or hashlib.sha256(row["sequence"].encode("ascii")).hexdigest()
        groups[seq_hash].append(row)

    selected: list[dict] = []
    for seq_hash, group in sorted(groups.items()):
        ranked = sorted(group, key=lambda r: (r.get("week", ""), r["pdb_id"].lower(), r["target_id"]))
        rep = ranked[0]
        rec = score_by_id[rep["target_id"]]
        sel = choose_model(rec["default_mean_atom_plddt"], rec["prime10_mean_atom_plddt"])
        out = {
            "target_id": rep["target_id"],
            "pdb_id": rep["pdb_id"],
            "week": rep.get("week", ""),
            "sequence_sha256": seq_hash,
            "sequence_length": rep.get("sequence_length") or rec.get("sequence_length", ""),
            "reference_count": len(group),
            "default_tm": rec["default_tm"],
            "default_lddt": rec.get("default_lddt", ""),
            "default_mean_atom_plddt": rec["default_mean_atom_plddt"],
            "prime10_tm": rec["prime10_tm"],
            "prime10_lddt": rec.get("prime10_lddt", ""),
            "prime10_mean_atom_plddt": rec["prime10_mean_atom_plddt"],
            "selected_model": sel,
            "selected_tm": rec[f"{sel}_tm"],
            "selected_lddt": rec.get(f"{sel}_lddt", ""),
        }
        selected.append(out)
    selected.sort(key=lambda r: (r["week"], r["target_id"]))
    return selected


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


def cmd_predict_and_score(args: argparse.Namespace) -> None:
    usalign_bin = args.usalign or shutil.which("USalign") or shutil.which("usalign")
    if not usalign_bin:
        raise FileNotFoundError("USalign executable not found; pass --usalign PATH.")

    fasta_seqs = read_fasta(args.fasta) if args.fasta else {}
    if args.catalog_tsv:
        catalog = []
        for row in read_tsv(args.catalog_tsv):
            tid = row.get("target_id") or row["pdb_id"]
            pdb_id = row.get("pdb_id") or tid[:4]
            seq = (
                row.get("sequence")
                or fasta_seqs.get(tid)
                or fasta_seqs.get(pdb_id)
                or fasta_seqs.get(pdb_id.upper())
                or fasta_seqs.get(pdb_id.lower())
            )
            if not seq:
                raise KeyError(f"Missing sequence for {tid}; pass --fasta or include a sequence column.")
            norm = dict(row)
            norm["target_id"] = tid
            norm["pdb_id"] = pdb_id
            norm["sequence"] = seq
            norm["sequence_length"] = row.get("sequence_length") or str(len(seq))
            catalog.append(norm)
    elif fasta_seqs:
        catalog = [
            {
                "target_id": tid,
                "pdb_id": tid[:4],
                "week": "",
                "sequence": seq,
                "sequence_length": str(len(seq)),
            }
            for tid, seq in fasta_seqs.items()
        ]
    else:
        raise ValueError("Provide --fasta (e.g. CAMEO-809.fasta) and/or --catalog-tsv.")

    fa_dir = args.output_dir / "single_fastas"
    def_dir = args.output_dir / "predictions_default"
    pri_dir = args.output_dir / "predictions_esmprime"
    for d in (fa_dir, def_dir, pri_dir):
        d.mkdir(parents=True, exist_ok=True)

    score_by_id: dict[str, dict] = {}
    for row in catalog:
        if row.get("esmfold_eligible", "True") != "True":
            continue
        tid = row["target_id"]
        pdb_id = row["pdb_id"]
        seq = row["sequence"]
        fa_path = fa_dir / f"{tid}.fasta"
        fa_path.write_text(f">{tid}\n{seq}\n")
        ref_str = row.get("reference_path") or row.get("reference_pdb")
        if ref_str:
            native_path = Path(ref_str)
        else:
            if not args.native_dir:
                raise ValueError(f"Missing reference_path for {tid}; pass --native-dir.")
            native_path = args.native_dir / f"{tid}.pdb"
            for cand in (
                f"{tid}.pdb", f"{tid}.cif",
                f"{pdb_id}.pdb", f"{pdb_id}.cif",
                f"{pdb_id.lower()}.pdb", f"{pdb_id.lower()}.cif",
                f"{pdb_id.upper()}.pdb", f"{pdb_id.upper()}.cif",
            ):
                if cand and (args.native_dir / cand).is_file():
                    native_path = args.native_dir / cand
                    break
        def_pdb = def_dir / f"{tid}.pdb"
        pri_pdb = pri_dir / f"{tid}.pdb"
        for out_pdb, adapter in ((def_pdb, None), (pri_pdb, args.adapter)):
            if out_pdb.is_file() and not args.overwrite:
                continue
            cmd = [sys.executable, str(args.esmprime_script), str(fa_path), str(out_pdb)]
            if adapter is not None:
                cmd += ["--adapter", str(adapter)]
            if args.paper_mode:
                cmd += ["--paper", args.paper_mode]
            subprocess.run(cmd, check=True)
        score_by_id[tid] = {
            "sequence_length": str(len(seq)),
            "default_tm": str(usalign_max_tm(def_pdb, native_path, usalign_bin)),
            "default_mean_atom_plddt": str(mean_atom_plddt(def_pdb)),
            "prime10_tm": str(usalign_max_tm(pri_pdb, native_path, usalign_bin)),
            "prime10_mean_atom_plddt": str(mean_atom_plddt(pri_pdb)),
        }

    distinct = deduplicate_distinct_sequences(catalog, score_by_id)
    write_tsv(args.output_dir / "a_cameo_distinct_sequences.tsv", distinct)
    print(json.dumps(summarize_cameo(distinct), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, help="Target FASTA (e.g. CAMEO-809.fasta).")
    parser.add_argument("--native-dir", type=Path, help="Directory with <pdb_id>.pdb/.cif references.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmprime.pt.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--catalog-tsv", type=Path, help="Optional CAMEO catalog TSV or Supplementary Data 3 CSV.")
    parser.add_argument("--esmprime-script", type=Path, default=Path(__file__).resolve().parents[2] / "esmprime.py")
    parser.add_argument("--paper-mode", default="cameo")
    parser.add_argument("--usalign")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cmd_predict_and_score(args)


if __name__ == "__main__":
    main()
