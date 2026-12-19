#!/usr/bin/env python3
"""Compute Figure 2d top-L/5 long-range contact precision for ESM-2 3B vs ESMPrime.

Protocol:
  - Experimental contact map: CB-CB distance < 8.0 A (CA fallback for Gly / missing CB),
    first model / first altloc from mmCIF, sequence separation |i - j| >= 6.
  - Predicted contact map: full-context `model.predict_contacts()` using ESM-2 3B
    (`esm2_t36_3B_UR50D` + contact regression head) in FP32 with `token_dropout=True`
    and `apply_mlm_masking=False`. For ESMPrime, merge rank-16 LoRA (`W + B @ A / 16`)
    and saved biases into the 216 wrapped linear layers before predicting contacts.
  - Metric: Top-(L // 5) precision among pairs with |i - j| >= 24 (`Long-range P@L/5`).

Outputs:
  - d_contact_precision.tsv (per-target base_contact, prime_contact, delta_precision)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sequence_mapping(target: str, reference: str) -> dict[int, int]:
    from Bio.Align import PairwiseAligner

    if target == reference:
        return dict(enumerate(range(len(target))))
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3
    aligner.mismatch_score = -4
    aligner.open_gap_score = -6
    aligner.extend_gap_score = -1
    aligner.target_end_gap_score = 0
    aligner.query_end_gap_score = 0
    best = next(iter(aligner.align(target, reference)))
    indices: dict[int, int] = {}
    for tblock, rblock in zip(*best.aligned):
        indices.update(zip(range(int(rblock[0]), int(rblock[1])), range(int(tblock[0]), int(tblock[1]))))
    return indices


def experimental_contacts_from_cif(cif_path: Path, chain: str, sequence: str, label_chain: bool = True) -> np.ndarray:
    """Binary contact map: CB (CA fallback) distance < 8 A, |i - j| >= 6."""
    import numpy as np
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    opener = gzip.open if str(cif_path).endswith(".gz") else open
    with opener(cif_path, "rt") as handle:
        cif = MMCIF2Dict(handle)

    labels = cif["_atom_site.label_asym_id"]
    if not label_chain:
        auth_to_label = {}
        for auth, label in zip(cif["_atom_site.auth_asym_id"], labels):
            auth_to_label.setdefault(auth, label)
        chain = auth_to_label.get(chain, chain)

    entities = dict(zip(cif["_struct_asym.id"], cif["_struct_asym.entity_id"]))
    polymers = dict(zip(cif["_entity_poly.entity_id"], cif["_entity_poly.pdbx_seq_one_letter_code_can"]))
    reference = "".join(polymers[entities[chain]].split()).upper()
    mapping = sequence_mapping(sequence, reference)

    names = cif["_atom_site.label_atom_id"]
    models = cif.get("_atom_site.pdbx_PDB_model_num", ["1"] * len(names))
    records = cif.get("_atom_site.group_PDB", ["ATOM"] * len(names))
    atoms: dict[int, dict[str, tuple[float, float, float]]] = {}
    for label, name, seqid, model, record, x, y, z in zip(
        labels, names, cif["_atom_site.label_seq_id"], models, records,
        cif["_atom_site.Cartn_x"], cif["_atom_site.Cartn_y"], cif["_atom_site.Cartn_z"],
    ):
        if label != chain or model != "1" or record != "ATOM" or name not in ("CA", "CB"):
            continue
        if seqid in (".", "?"):
            continue
        idx = mapping.get(int(seqid) - 1)
        if idx is not None:
            atoms.setdefault(idx, {}).setdefault(name, (float(x), float(y), float(z)))

    coords = np.full((len(sequence), 3), np.nan, dtype=np.float32)
    for idx, atom_map in atoms.items():
        coords[idx] = atom_map.get("CB", atom_map.get("CA"))

    distances = np.sqrt(np.sum((coords[:, None] - coords[None, :]) ** 2, axis=-1))
    sep = np.abs(np.arange(len(sequence))[:, None] - np.arange(len(sequence))[None, :])
    return ((distances < 8.0) & (sep >= 6)).astype(np.float32)


def precision_at_topk(pred: np.ndarray, exp: np.ndarray, denom: int = 5, seq_sep: int = 24) -> float:
    import numpy as np

    length = pred.shape[0]
    iu = np.triu_indices(length, k=seq_sep)
    if len(iu[0]) == 0:
        return float("nan")
    pred_u = pred[iu]
    exp_u = exp[iu]
    k = min(max(1, length // denom), len(pred_u))
    top = np.argsort(pred_u)[-k:]
    return float(np.mean(exp_u[top] > 0.5))


def load_esm2_with_optional_adapter(adapter_path: Path | None, device: str):
    import torch
    import esm

    model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    if adapter_path is not None:
        ckpt = torch.load(adapter_path, map_location="cpu", weights_only=False)
        adapters = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        modules = sorted(k[:-7] for k in adapters if k.endswith(".lora_A"))
        with torch.no_grad():
            for name in modules:
                layer = model.get_submodule(name)
                a = adapters[name + ".lora_A"].float()
                b = adapters[name + ".lora_B"].float()
                bias = adapters[name + ".bias"].float()
                layer.weight.data.add_((b @ a) * (1.0 / a.shape[0]))
                layer.bias.data.copy_(bias)
    model = model.float().eval().to(device)
    return model, alphabet.get_batch_converter()


def predict_contact_map(seq: str, model, batch_converter, device: str) -> np.ndarray:
    import torch

    _, _, tokens = batch_converter([("protein", seq)])
    with torch.no_grad():
        contacts = model.predict_contacts(tokens.to(device))[0].cpu().numpy()
    return contacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-tsv", type=Path, required=True,
                        help="TSV with target_id (or id), sequence, cif_path, chain, default_tm, prime_tm.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmprime.pt adapter weights.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--auth-chain", action="store_true", help="Interpret `chain` column as auth_asym_id.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import numpy as np
    import torch
    from scipy import stats

    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False

    manifest = read_tsv(args.manifest_tsv)
    exp_maps = {}
    for row in manifest:
        tid = row.get("id") or row["target_id"]
        exp_maps[tid] = experimental_contacts_from_cif(
            Path(row["cif_path"]), row["chain"], row["sequence"], label_chain=not args.auth_chain
        )

    base_model, converter = load_esm2_with_optional_adapter(None, args.device)
    base_scores = {}
    for row in manifest:
        tid = row.get("id") or row["target_id"]
        pred = predict_contact_map(row["sequence"], base_model, converter, args.device)
        base_scores[tid] = precision_at_topk(pred, exp_maps[tid], denom=5, seq_sep=24)
    del base_model
    torch.cuda.empty_cache()

    prime_model, converter = load_esm2_with_optional_adapter(args.adapter, args.device)
    rows: list[dict] = []
    for row in manifest:
        tid = row.get("id") or row["target_id"]
        pred = predict_contact_map(row["sequence"], prime_model, converter, args.device)
        p_score = precision_at_topk(pred, exp_maps[tid], denom=5, seq_sep=24)
        b_score = base_scores[tid]
        out_row = dict(row)
        out_row["id"] = tid
        out_row["base_contact"] = b_score
        out_row["prime_contact"] = p_score
        out_row["delta_precision"] = p_score - b_score
        if "default_tm" in row and "prime_tm" in row and "delta_tm" not in row:
            out_row["delta_tm"] = float(row["prime_tm"]) - float(row["default_tm"])
        rows.append(out_row)

    write_tsv(args.output_dir / "d_contact_precision.tsv", rows)
    deltas = np.array([r["delta_precision"] for r in rows], dtype=float)
    summary = {
        "n": len(rows),
        "base_mean_pal5": float(np.mean([r["base_contact"] for r in rows])),
        "prime_mean_pal5": float(np.mean([r["prime_contact"] for r in rows])),
        "mean_delta_pal5": float(deltas.mean()),
        "prime_better_count": int((deltas > 0).sum()),
        "wilcoxon_p": float(stats.wilcoxon(deltas).pvalue),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
