# Structure prediction

## Downloads

- [ESMPrime adapter weights](https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmprime.pt) (109.7 MB)
- [ESMFold2-Prime adapter weights](https://github.com/CSSB-SNU/esm_prime/releases/download/v1.0.0/esmfold2prime.adapter.pt) (237.5 MB)
- [Designed training sequences and checksums (v1.0.0)](https://github.com/CSSB-SNU/esm_prime/releases/tag/v1.0.0) · 91,258,421 sequences in four independently usable gzip-compressed FASTA files.

## Containers

[Build and run ESMPrime or ESMFold2-Prime with Docker](docker/README.md).

## ESMPrime

Use a CUDA environment with fair-esm ESMFold v1. Supply a single-record FASTA and the path to the ESMPrime adapter.

```bash
python esmprime.py target.fasta prediction.pdb --adapter esmprime.pt
```

For Default ESMFold, omit `--adapter`. To print the TM-score, add `--native native.pdb` with USalign on your PATH. To reproduce benchmark settings, add `--paper ef-low640` or `--paper cameo`.

## ESMFold2-Prime inference

Run in the Biohub ESMFold2 CUDA environment with `esmc_lora.py` beside `esmfold2prime.py`.

Use one FASTA record per chain. This dummy two-chain example writes the predicted complex to `dimer.cif`.

```bash
cat > dimer.fasta <<'FASTA'
>chain_A
MAGESKLTAVQELGNS
>chain_B
MSTVQANLKEAGDTLS
FASTA
python esmfold2prime.py dimer.fasta dimer.cif --adapter esmfold2prime.adapter.pt
```

For a monomer, supply one record. Add `--native native.pdb` with USalign on your PATH to print the paper’s three-seed mean TM-score. Score complex interfaces separately with DockQ.
