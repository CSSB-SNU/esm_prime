# Docker inference

Run the build commands from the repository root. For prediction, place a single-record `target.fasta` and the matching adapter in your current directory. Each image downloads its base weights into a named Docker volume on first use.

## ESMPrime

Download the [ESMPrime adapter](https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmprime.pt).

```bash
docker build --platform linux/amd64 -f docker/esmprime/Dockerfile -t esmprime:local .
docker run --rm --gpus all -v "$PWD:/work" -v esmprime-weights:/cache/torch \
  esmprime:local target.fasta prediction.pdb --adapter esmprime.pt
```

## ESMFold2-Prime

Monomer inference requires an NVIDIA GPU with BF16 and FlashAttention 2 support.

Download the [ESMFold2-Prime adapter](https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmfold2prime.adapter.pt).

```bash
docker build --platform linux/amd64 -f docker/esmfold2prime/Dockerfile -t esmfold2prime:monomer-v2 .
docker run --rm --gpus device=0 -v "$PWD:/work" -v esmfold2prime-weights:/cache/huggingface \
  esmfold2prime:monomer-v2 target.fasta prediction.pdb --adapter esmfold2prime.adapter.pt
```

Add `--native native.pdb` to report the mean native-length-normalized TM-score over seeds 0, 1, and 2.
