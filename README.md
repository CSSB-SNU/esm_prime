# ESMPrime & ESMFold2-Prime

Single-sequence protein structure prediction with LoRA-adapted ESMFold v1 (**ESMPrime**) and Biohub ESMFold2 (**ESMFold2-Prime**).

## Downloads

- [ESMPrime adapter weights](https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmprime.pt) (109.7 MB)
- [ESMFold2-Prime adapter weights](https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmfold2prime.adapter.pt) (237.5 MB)
- [Designed training sequences and checksums (`v1.0.0`)](https://github.com/CSSB-SNU/esm_prime/releases/tag/v1.0.0) · 91,258,421 sequences in four gzip-compressed FASTA parts (`SHA256SUMS` included).

## System requirements

### Hardware
An **NVIDIA CUDA GPU is required** (CPU-only execution is not supported).
- **ESMPrime**: NVIDIA GPU with ≥24 GB VRAM (ESM-2 3B runs in FP32 with the adapter), ~16 GB RAM, and ~9 GB disk space for cached base weights.
- **ESMFold2-Prime**: Ampere-or-newer NVIDIA GPU supporting BF16 and FlashAttention 2 (≥24 GB VRAM for short monomers; ≥48 GB VRAM recommended for longer chains and complexes), ~32 GB RAM, and ~27 GB disk space for cached base weights.

### Operating system and software dependencies
Recommended setup uses Linux x86-64 with Docker and the NVIDIA Container Toolkit ([docker/README.md](docker/README.md)). Exact pinned dependencies are specified in each Dockerfile:
- **ESMPrime** (`docker/esmprime/Dockerfile`): Python 3.7, PyTorch `1.12.1` (CUDA `11.3`, cuDNN `8`), NVIDIA `libcublas 11.10.3.66`, `fair-esm` (`2b36991`), `openfold` (`4b41059`), `dllogger` (`0540a43`), `numpy 1.21.5`, `scipy 1.7.1`, `biopython 1.79`, `dm-tree 0.1.6`, `einops 0.6.1`, `ml-collections 0.1.0`, `omegaconf 2.3.0`, `pytorch-lightning 1.5.10`, `torchmetrics 0.11.4`, `protobuf 3.20.3`, and optional `USalign` (`92b0ad0`).
- **ESMFold2-Prime** (`docker/esmfold2prime/Dockerfile`): `nvcr.io/nvidia/pytorch:25.12-py3` (Python 3.12, PyTorch `2.10.0a0+b4e4ee81d3.nv25.12`, CUDA `13.1`, Transformer Engine, FlashAttention 2), Biohub `esm` (`917af90`), `transformers` (`3a8956f`, patched in the Dockerfile), `accelerate 1.14.0`, `biopython 1.88`, `biotite 1.7.1`, `biotraj 1.2.2`, `huggingface-hub 0.36.2`, `rdkit 2026.3.5`, and optional `USalign` (`177cc8a`).

### Tested environments
- **Host**: Rocky Linux 8.10 (x86-64), Docker 26.1.3, NVIDIA driver 570.124.06 (also tested via Apptainer/Singularity on Slurm).
- **GPUs**: ESMPrime tested on NVIDIA RTX A5000 (24 GB) and RTX A6000 (48 GB); ESMFold2-Prime tested on NVIDIA RTX A5000 (24 GB), RTX A6000 (48 GB), and B200.

## Installation

```bash
git clone https://github.com/CSSB-SNU/esm_prime.git
cd esm_prime
curl -fLO https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmprime.pt
curl -fLO https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmfold2prime.adapter.pt

docker build --platform linux/amd64 -f docker/esmprime/Dockerfile -t esmprime:local .
docker build --platform linux/amd64 -f docker/esmfold2prime/Dockerfile -t esmfold2prime:monomer-v2 .
```

- **Typical install time**: ~10–15 min per container image on a Linux workstation with broadband. The first prediction downloads public base weights into the mounted cache (~8.5 GB for ESMPrime; ~26.3 GB for ESMFold2-Prime, typically 2–10 min).
- You may also run `esmprime.py` or `esmfold2prime.py` directly in an existing matching CUDA Python environment (keep `esmc_lora.py` alongside `esmfold2prime.py`).

## Demo

Sample inputs are in `demo/` (`4cgs_A.fasta` and `4cgs_A_native.pdb` from Figure 1e; `dimer.fasta` for two-chain ESMFold2-Prime).

### ESMPrime (monomer)

```bash
# ESMPrime (or run directly with: python esmprime.py ...)
docker run --rm --gpus all -v "$PWD:/work" -v esmprime-weights:/cache/torch \
  esmprime:local demo/4cgs_A.fasta 4cgs_A_prime.pdb \
  --adapter esmprime.pt --native demo/4cgs_A_native.pdb

# Default ESMFold baseline (omit --adapter)
docker run --rm --gpus all -v "$PWD:/work" -v esmprime-weights:/cache/torch \
  esmprime:local demo/4cgs_A.fasta 4cgs_A_default.pdb \
  --native demo/4cgs_A_native.pdb
```

- **Expected output**: `4cgs_A_prime.pdb` and `4cgs_A_default.pdb` (173 Cα atoms, pLDDT in the B-factor column) and stdout:
  - ESMPrime: `TM-score 0.92218`
  - Default ESMFold: `TM-score ~0.28–0.29` (`0.29045` on RTX A6000; `0.28211` on RTX A5000; minor cross-GPU variation from stock `fair-esm` FP16)
- **Expected runtime**: ~1–2 min per run on an NVIDIA RTX A5000/A6000 once base weights are cached (~50 s for Default ESMFold; ~80–120 s for ESMPrime including FP32 weight load; excludes one-time 8.5 GB download).

### ESMFold2-Prime (monomer and complex)

```bash
# Monomer (3-seed mean TM-score)
docker run --rm --gpus device=0 -v "$PWD:/work" -v esmfold2prime-weights:/cache/huggingface \
  esmfold2prime:monomer-v2 demo/4cgs_A.fasta 4cgs_A_ef2prime.pdb \
  --adapter esmfold2prime.adapter.pt --native demo/4cgs_A_native.pdb

# Two-chain complex
docker run --rm --gpus device=0 -v "$PWD:/work" -v esmfold2prime-weights:/cache/huggingface \
  esmfold2prime:monomer-v2 demo/dimer.fasta dimer.cif --adapter esmfold2prime.adapter.pt
```

- **Expected output**:
  - Monomer (`4cgs_A`): writes `4cgs_A_ef2prime.pdb`, `4cgs_A_ef2prime.seed1.pdb`, and `4cgs_A_ef2prime.seed2.pdb`, prints per-seed `pTM` (~0.88–0.89) and `Seed {0,1,2} TM-score` (~0.95–0.98), and `Mean TM-score ~0.96–0.97` (`0.96755` on RTX A5000; `0.96173` on RTX A6000; `0.97014` on B200).
  - Complex (`dimer.fasta`): writes `dimer.cif` and prints `dimer.cif  seed 0  sample 0  pTM ~0.49` (`0.485808` on RTX A5000).
- **Expected runtime**: ~1.5–2.5 min for 3-seed `4cgs_A` and ~1 min for `dimer.fasta` on an RTX A5000/A6000 once weights are cached (excludes one-time 26.3 GB download).

## Instructions for use

- **ESMPrime**: Supply a single-record FASTA and `.pdb` output path (`python esmprime.py target.fasta prediction.pdb --adapter esmprime.pt`). Omit `--adapter` for Default ESMFold; add `--native native.pdb` (with `USalign` on `PATH` or via `--usalign`/`USALIGN`) to print TM-score.
- **ESMFold2-Prime**: Supply one FASTA record per chain in assembly order (repeat records for homomers; `.pdb`, `.cif`, or `.mmcif` output): `python esmfold2prime.py chains.fasta complex.cif --adapter esmfold2prime.adapter.pt --seed 0 --samples 1`. For monomers, add `--native native.pdb` (with default seed/samples) for the 3-seed mean TM-score. Score complex interfaces separately with DockQ.

### Reproducing manuscript settings
- **ESMPrime exact parity**: Omit `--paper` for general inference (clean FASTA sequences; stock `fair-esm` FP16 encoder for Default ESMFold, FP32 encoder for ESMPrime to avoid FP16 rounding of merged LoRA weights). Passing `--paper ef-low640` or `--paper cameo` reproduces the exact archived benchmark runners—which kept a trailing FASTA newline (mapped to `X` by `fair-esm`) and ran Default ESMFold's encoder in FP32 on CAMEO to match ESMPrime's precision. These differences have only minor numerical effects (e.g. `0.93731` / `0.27799` on RTX A6000 with `--paper ef-low640` vs `0.92218` / `0.28–0.29` on `demo/4cgs_A.fasta`). Benchmark target lists and scores are in Supplementary Data 1–4.
- **Manuscript quantitative results**: Figure-by-figure reproduction scripts and the EF-Low640 (`640` targets) and CAMEO-809 (`809` targets) benchmark FASTAs are in [`data/`](data/README.md).
- **Designed training library**: Download the four parts and `SHA256SUMS` from [`v1.0.0`](https://github.com/CSSB-SNU/esm_prime/releases/tag/v1.0.0) and verify with `sha256sum -c --ignore-missing SHA256SUMS` (or `sha256sum -c SHA256SUMS` when both adapters are in the same directory).
