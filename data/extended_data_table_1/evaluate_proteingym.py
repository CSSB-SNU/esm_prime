#!/usr/bin/env python3
"""Generate Extended Data Table 1 ProteinGym zero-shot DMS substitution metrics.

Protocol:
  - Load `esm2_t36_3B_UR50D` (base) and merged rank-16 ESMPrime (`W + B @ A / 16`
    + saved biases, FP32, `token_dropout=True`).
  - Score all 217 ProteinGym DMS substitution assays using ProteinGym's official
    masked-marginal scorer (`compute_fitness.py`).
  - Aggregate across all 217 assays and the 66-assay stability subset using
    ProteinGym's official `performance_DMS_benchmarks.py` (within-protein averaging,
    then across functions).

Outputs:
  - Spearman_per_assay.csv, AUC_per_assay.csv, MCC_per_assay.csv,
    NDCG_per_assay.csv, Top_recall_per_assay.csv
  - stability_spearman_per_assay.tsv
  - aggregate_metrics.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

METRICS = ("Spearman", "AUC", "MCC", "NDCG", "Top_recall")


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def merge_esmprime_checkpoint(base_weights: Path, contact_weights: Path, adapter: Path, out_ckpt: Path) -> None:
    """Export a merged FP32 ESM-2 checkpoint directly consumable by ProteinGym compute_fitness.py."""
    import torch
    import esm

    base_data = torch.load(base_weights, map_location="cpu", weights_only=False)
    cfg = base_data["cfg"]
    contact_data = torch.load(contact_weights, map_location="cpu", weights_only=False)
    model, _ = esm.pretrained.load_model_and_alphabet_core("esm2_t36_3B_UR50D", base_data, contact_data)

    ckpt = torch.load(adapter, map_location="cpu", weights_only=False)
    adapters = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    modules = sorted(k[:-7] for k in adapters if k.endswith(".lora_A"))
    with torch.no_grad():
        for name in modules:
            layer = model.get_submodule(name)
            a = adapters[name + ".lora_A"].float()
            b = adapters[name + ".lora_B"].float()
            bias = adapters[name + ".bias"].float()
            layer.weight.add_((b @ a) * (1.0 / a.shape[0]))
            layer.bias.copy_(bias)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "model": model.float().state_dict()}, out_ckpt)


def cmd_run(args: argparse.Namespace) -> None:
    import pandas as pd

    pg_dir = args.proteingym_dir
    scorer = pg_dir / "proteingym/baselines/esm/compute_fitness.py"
    evaluator = pg_dir / "proteingym/performance_DMS_benchmarks.py"
    mapping_csv = pg_dir / "reference_files/DMS_substitutions.csv"

    merged_ckpt = args.output_dir / "esm2_3b_esmprime_merged_fp32.pt"
    if not merged_ckpt.is_file() or args.overwrite:
        merge_esmprime_checkpoint(args.base_weights, args.contact_weights, args.adapter, merged_ckpt)

    mapping = pd.read_csv(mapping_csv)
    scores_base = args.output_dir / "scores_esm2"
    scores_prime = args.output_dir / "scores_esmprime"
    merged_dir = args.output_dir / "merged_scores"
    for d in (scores_base, scores_prime, merged_dir):
        d.mkdir(parents=True, exist_ok=True)

    for idx in range(len(mapping)):
        for ckpt_path, out_dir in ((args.base_weights, scores_base), (merged_ckpt, scores_prime)):
            subprocess.run(
                [
                    sys.executable, str(scorer),
                    "--model-location", str(ckpt_path),
                    "--dms-input", str(args.dms_data_dir),
                    "--dms-output", str(out_dir),
                    "--dms-index", str(idx),
                    "--dms-mapping", str(mapping_csv),
                    "--scoring-strategy", "masked-marginals",
                    "--model_type", "ESM2",
                ],
                check=True,
            )

    for _, row in mapping.iterrows():
        assay_id = row["DMS_id"]
        dms_file = args.dms_data_dir / row["DMS_filename"]
        base_df = pd.read_csv(scores_base / f"{assay_id}.csv").set_index("mutant")
        prime_df = pd.read_csv(scores_prime / f"{assay_id}.csv").set_index("mutant")
        data = pd.read_csv(dms_file, usecols=["mutant", "DMS_score", "DMS_score_bin"])
        base_col = [c for c in base_df.columns if c not in ("mutant", "mutated_sequence", "DMS_score", "DMS_score_bin")][-1]
        prime_col = [c for c in prime_df.columns if c not in ("mutant", "mutated_sequence", "DMS_score", "DMS_score_bin")][-1]
        data["esm2_original"] = base_df.loc[data["mutant"], base_col].to_numpy()
        data["esm_prime_fixloss"] = prime_df.loc[data["mutant"], prime_col].to_numpy()
        data.to_csv(merged_dir / f"{assay_id}.csv", index=False)

    cfg = {
        "model_list_zero_shot_substitutions_DMS": {
            name: {
                "input_score_name": name,
                "location": ".",
                "directionality": 1,
                "key": "mutant",
                "model_type": "Single sequence",
            }
            for name in ("esm2_original", "esm_prime_fixloss")
        }
    }
    cfg_path = args.output_dir / "config_eval.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    perf_dir = args.output_dir / "performance"
    subprocess.run(
        [
            sys.executable, str(evaluator),
            "--input_scoring_files_folder", str(merged_dir),
            "--output_performance_file_folder", str(perf_dir),
            "--DMS_reference_file_path", str(mapping_csv),
            "--DMS_data_folder", str(args.dms_data_dir),
            "--config_file", str(cfg_path),
        ],
        check=True,
    )

    agg_rows: list[dict] = []
    for metric in METRICS:
        summary_df = pd.read_csv(perf_dir / metric / f"Summary_performance_DMS_substitutions_{metric}.csv").set_index("Model_name")
        agg_rows.append(
            {
                "Metric": metric.replace("_", " "),
                "ESM2": round(float(summary_df.loc["esm2_original", f"Average_{metric}"]), 3),
                "ESM Prime": round(float(summary_df.loc["esm_prime_fixloss", f"Average_{metric}"]), 3),
            }
        )
        if metric == "Spearman":
            agg_rows.append(
                {
                    "Metric": "    Stability",
                    "ESM2": round(float(summary_df.loc["esm2_original", "Function_Stability"]), 3),
                    "ESM Prime": round(float(summary_df.loc["esm_prime_fixloss", "Function_Stability"]), 3),
                }
            )
            dms_df = pd.read_csv(perf_dir / metric / f"DMS_substitutions_{metric}_DMS_level.csv")
            stab = dms_df[dms_df["Selection Type"].str.lower() == "stability"]
            stab.to_csv(args.output_dir / "stability_spearman_per_assay.tsv", sep="\t", index=False)

    write_tsv(args.output_dir / "aggregate_metrics.tsv", agg_rows)
    print(json.dumps({"aggregate_metrics": agg_rows}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proteingym-dir", type=Path, required=True, help="Local checkout of ProteinGym.")
    parser.add_argument("--dms-data-dir", type=Path, required=True, help="Directory with DMS_ProteinGym_substitutions CSVs.")
    parser.add_argument("--base-weights", type=Path, required=True, help="Path to esm2_t36_3B_UR50D.pt.")
    parser.add_argument("--contact-weights", type=Path, required=True, help="Path to esm2_t36_3B_UR50D-contact-regression.pt.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmprime.pt.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
