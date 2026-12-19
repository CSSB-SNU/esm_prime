#!/usr/bin/env python3
"""Generate Extended Data Figure 3a-c ProteinTTT 6-method comparison tables on EF-Low640.

Protocol:
  - Uses the released 30-step ESMFold ProteinTTT configuration (`steps=30`,
    `batch_size=4`, `grad_accum_steps=4`, SGD `lr=4e-4`, LoRA rank 8, alpha 32,
    mask ratio 0.15, crop size 1024, seed 0), resetting weights and RNGs per target.
  - Run from either Default ESMFold or ESMPrime initialization (prepared via
    `merge_prime_for_ttt.py`).
  - For 10-step and 30-step endpoints, select the step in `[0..10]` or `[0..30]`
    with the highest mean atom pLDDT (excluding nonfinite candidates).
  - Score selected predictions with USalign max-TM (and optional all-atom lDDT).

Outputs:
  - ttt_scores.tsv (target_id, index, step0_tm, steps10_tm, steps30_tm)
  - predictions/<target_id>_step{0,10,30}.pdb
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess

TM_RE = re.compile(r"TM-score=\s*([0-9.]+)")


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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


def usalign_max_tm(prediction: Path, native: Path, usalign_bin: str) -> float:
    proc = subprocess.run(
        [usalign_bin, str(prediction), str(native), "-mol", "prot"],
        check=True,
        capture_output=True,
        text=True,
    )
    scores = [Decimal(m.group(1)) for m in TM_RE.finditer(proc.stdout)]
    if len(scores) < 2:
        raise RuntimeError(f"Expected >=2 TM-scores from USalign for {prediction}")
    return float(max(scores[0], scores[1]))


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


def cmd_run(args: argparse.Namespace) -> None:
    import torch
    from proteinttt.base import TTTConfig
    from proteinttt.models.esmfold import ESMFoldTTT

    usalign_bin = args.usalign or shutil.which("USalign") or shutil.which("usalign")
    if not usalign_bin:
        raise FileNotFoundError("USalign executable not found; pass --usalign PATH.")

    records = read_fasta(args.fasta)
    pred_dir = args.output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    cfg = TTTConfig(
        steps=30,
        batch_size=4,
        grad_accum_steps=4,
        lr=4e-4,
        lora_rank=8,
        lora_alpha=32,
        mask_ratio=0.15,
        crop_size=1024,
        seed=0,
    )

    model = ESMFoldTTT.from_pretrained(cfg=cfg)
    if args.merged_esm2_weights:
        state = torch.load(args.merged_esm2_weights, map_location="cpu", weights_only=False)
        model.esm.load_state_dict(state["model"] if "model" in state else state, strict=True)
    model = model.eval().cuda()

    rows: list[dict] = []
    for idx, (tid, seq) in enumerate(records):
        model.ttt_reset()
        best = {0: (-1.0, None), 10: (-1.0, None), 30: (-1.0, None)}
        # Step 0 baseline + 30 TTT steps with highest mean atom pLDDT selection over [0..10] and [0..30].
        for step in range(31):
            if step > 0:
                model.ttt(seq, steps=1)
            with torch.no_grad():
                out = model.infer(seq)
                plddt = float(out["mean_plddt"].detach().cpu().item())
                pdb_txt = model.output_to_pdb(out)[0]
            if not (plddt == plddt):  # NaN guard
                continue
            if step == 0:
                best[0] = (plddt, pdb_txt)
            if step <= 10 and plddt > best[10][0]:
                best[10] = (plddt, pdb_txt)
            if plddt > best[30][0]:
                best[30] = (plddt, pdb_txt)

        native_pdb = _resolve_native_pdb(args.native_dir, tid)
        scores = {}
        for endpoint in (0, 10, 30):
            out_pdb = pred_dir / f"{tid}_step{endpoint}.pdb"
            out_pdb.write_text(best[endpoint][1])
            scores[endpoint] = usalign_max_tm(out_pdb, native_pdb, usalign_bin)
        rows.append(
            {
                "target_id": tid,
                "index": idx,
                "step0_tm": scores[0],
                "steps10_tm": scores[10],
                "steps30_tm": scores[30],
            }
        )

    write_tsv(args.output_dir / "ttt_scores.tsv", rows)
    summary = {
        "targets": len(rows),
        "output": str(args.output_dir / "ttt_scores.tsv"),
        "mean_step0_tm": statistics.mean(r["step0_tm"] for r in rows),
        "mean_steps10_tm": statistics.mean(r["steps10_tm"] for r in rows),
        "mean_steps30_tm": statistics.mean(r["steps30_tm"] for r in rows),
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True, help="EF-Low640 target FASTA.")
    parser.add_argument("--native-dir", type=Path, required=True, help="Directory with <target_id>.pdb references.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merged-esm2-weights", type=Path, help="Merged FP16 ESMPrime weights from merge_prime_for_ttt.py.")
    parser.add_argument("--usalign")
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
