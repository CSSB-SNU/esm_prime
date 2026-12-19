# Reproducing Quantitative Manuscript Results

Scripts organized by figure/table to reproduce quantitative results computable from the bundled benchmark FASTAs, `v1.0.0` release assets, Supplementary Data 1–4 CSVs, and public databases/tools (training scripts and scripts requiring unreleased ablation or target-specific oracle checkpoints are omitted). Every script supports `--help`.

## 1. Shared prerequisites

- **Included benchmark FASTAs**: `data/figure_1/EF-Low640.fasta` (`640` targets, matching Supplementary Data 1–2) and `data/figure_5/CAMEO-809.fasta` (`809` distinct single-chain monomers, matching Supplementary Data 3).
- **Released weights & sequences ([`v1.0.0`](https://github.com/CSSB-SNU/esm_prime/releases/tag/v1.0.0))**: `esmprime.pt`, `esmfold2prime.adapter.pt`, and `cath_4_3_0_designed_pr_25_50_75_100_clu_rep_seq.part0{1..4}.fasta.gz` (reconstruct via `gzip -dc cath_4_3_0_designed_pr_25_50_75_100_clu_rep_seq.part0[1-4].fasta.gz > cath_designs.fasta`).
- **Supplementary Data 1–4 CSVs**: `01_EF-Low640_ESMFold_vs_ESMPrime.csv` (and `02`–`04`) from the manuscript supplementary material can be passed directly wherever a panel or Figure 1 target table is expected below.
- **Environments**: ESMPrime (`docker/esmprime/Dockerfile`, `fair-esm` + `USalign`) and ESMFold2-Prime (`docker/esmfold2prime/Dockerfile`, Biohub `esm` + `USalign`) from the repository root.
- **External tools** (only needed for the respective figures): `g++` (OpenMP), `MMseqs2`, `Foldseek`, `Chainsaw`, `DockQ` v2, `mdtraj`, `Biopython`, `LigandMPNN`, `ProteinTTT`, `ProteinGym`.
- **Compile `neff80`** (Figures 2a–b and 3d):

```bash
g++ -O3 -std=c++17 -fopenmp data/figure_2/neff80.cpp -o data/figure_2/neff80
```

---

## 2. Figure-by-figure reproduction

### Figure 1 (EF-Low640 & partial redesign)
- **Partial redesign patch** (`data/figure_1/ligandmpnn_partial_redesign.patch`): adds `--percent_residues_to_redesign` (PR25/50/75/100) to LigandMPNN commit `091ab1ff5fb4d13854cf6a7c41ec531e1d9d3e67`.
- **EF-Low640 predictions & pre/post CATH v4.3.0 (`2019-07-01`) outcome counts** (`bcd_targets.tsv`; optional `--metadata` adds `d_outcome_counts.tsv`):

```bash
python data/figure_1/evaluate_eflow640.py \
  --fasta data/figure_1/EF-Low640.fasta --native-dir natives/ --adapter esmprime.pt \
  --paper-mode ef-low640 --output-dir out/fig1
```

### Figure 2 (Homology depth, scaffold coverage, and contact precision)
- **Panels a–b (MMseqs2 Neff80)** (`ab_mmseqs_neff_per_target.tsv`, `ab_mmseqs_neff_group_summary.tsv`; `--panel-tsv` accepts `01_EF-Low640_ESMFold_vs_ESMPrime.csv` or a custom panel TSV including well-predicted targets):

```bash
bash data/figure_2/run_mmseqs_search.sh data/figure_1/EF-Low640.fasta uniref50.fasta out/fig2/natural.alignments.tsv.gz 32 130G
bash data/figure_2/run_mmseqs_search.sh data/figure_1/EF-Low640.fasta cath_designs.fasta out/fig2/designed.alignments.tsv.gz 32 310G
python data/figure_2/compute_mmseqs_neff.py \
  --panel-tsv 01_EF-Low640_ESMFold_vs_ESMPrime.csv --query-fasta data/figure_1/EF-Low640.fasta \
  --natural-alignments out/fig2/natural.alignments.tsv.gz \
  --designed-alignments out/fig2/designed.alignments.tsv.gz \
  --neff-bin data/figure_2/neff80 --output-dir out/fig2 --threads 16
```

- **Panel c (CATH v4.3.0 scaffold coverage via Chainsaw + Foldseek/TM-align)** (`c_scaffold_coverage_*.tsv`):

```bash
python data/figure_2/compute_scaffold_coverage.py \
  --panel-tsv 01_EF-Low640_ESMFold_vs_ESMPrime.csv --fasta data/figure_1/EF-Low640.fasta \
  --pdb-dir natives/ --chainsaw-tsv chainsaw.tsv \
  --cath-foldseek-db cath_v43_foldseek_db --output-dir out/fig2c
```

- **Panel d (ESM-2 vs. ESMPrime long-range L/5 contact precision)** (`d_contact_precision.tsv`):

```bash
python data/figure_2/compute_contact_precision.py \
  --manifest-tsv contact_manifest.tsv --adapter esmprime.pt --auth-chain --output-dir out/fig2d
```

### Figure 3 (Own-backbone design refolding & oracle Neff; panels a, d)
- Combine per-target PR25/50/75/100 LigandMPNN designs (`1,024` sequences/target), refold sampled designs with Default ESMFold (`a_refolded_designs.tsv`, `b_design_refolding_medians.tsv`), and compute own-backbone Neff80 (`d_mmseqs_oracle_neff_*.tsv`):

```bash
python data/figure_3/combine_designs.py --design-base designs/ --target-list targets.txt
python data/figure_3/evaluate_design_refolding.py \
  --design-base designs/ --target-list sampled100.txt --native-dir natives/ --output-dir out/fig3a
python data/figure_3/compute_oracle_neff.py \
  --fig2-neff-tsv out/fig2/ab_mmseqs_neff_per_target.tsv --query-fasta data/figure_1/EF-Low640.fasta \
  --natural-alignments out/fig2/natural.alignments.tsv.gz --design-base designs/ \
  --neff-bin data/figure_2/neff80 --output-dir out/fig3d
```

### Figure 5 (CAMEO, ESMFold2-Prime on EF-Low640, and FoldBench Ab-Ag)
- **Panel a (CAMEO-809 distinct monomers)** (`a_cameo_distinct_sequences.tsv`):

```bash
python data/figure_5/evaluate_cameo_distinct.py \
  --fasta data/figure_5/CAMEO-809.fasta --native-dir cameo_natives/ \
  --adapter esmprime.pt --paper-mode cameo --output-dir out/fig5a
```

- **Panels b–c (3-seed ESMFold2 vs. ESMFold2-Prime on EF-Low640)** (`bc_per_target_tm_scores_and_rescues.tsv`, `b_venn_regions.tsv`; `--fig1-targets-tsv` accepts `out/fig1/bcd_targets.tsv` or `01_EF-Low640_ESMFold_vs_ESMPrime.csv`):

```bash
python data/figure_5/evaluate_esmfold2_eflow640.py \
  --fasta data/figure_1/EF-Low640.fasta --native-dir natives/ --fig1-targets-tsv out/fig1/bcd_targets.tsv \
  --adapter esmfold2prime.adapter.pt --output-dir out/fig5bc
```

- **Panels d–e (FoldBench 87 Ab-Ag complexes, DockQ v2)** (`d_foldbench_target_scores.tsv`, `d_foldbench_interface_changes.tsv`):

```bash
python data/figure_5/evaluate_foldbench_abag.py \
  --manifest-tsv foldbench_abag_manifest.tsv --adapter esmfold2prime.adapter.pt --output-dir out/fig5d
```

### Extended Data Figure 1 (CATH topology coverage & secondary structure; panels b–e)
```bash
python data/extended_data_figure_1/count_cath_topologies.py \
  --training-fasta cath_4_3_0_designed_pr_25_50_75_100_clu_rep_seq.part0*.fasta.gz \
  --cath-release cath-b-newest-latest-release.txt --output-dir out/ed1bcd
python data/extended_data_figure_1/compute_sse_bins.py \
  --targets-tsv out/fig1/bcd_targets.tsv --native-dir natives/ --output-dir out/ed1e
```

### Extended Data Figure 3 (ProteinTTT comparison & Chainsaw domain wins)
```bash
python data/extended_data_figure_3/merge_prime_for_ttt.py \
  --base-weights esm2_t36_3B_UR50D.pt --contact-weights esm2_t36_3B_UR50D-contact-regression.pt \
  --adapter esmprime.pt --output prime_merged_fp16.pt
python data/extended_data_figure_3/run_proteinttt_eval.py \
  --fasta data/figure_1/EF-Low640.fasta --native-dir natives/ --output-dir out/ed3_default_ttt
python data/extended_data_figure_3/run_proteinttt_eval.py \
  --fasta data/figure_1/EF-Low640.fasta --native-dir natives/ \
  --merged-esm2-weights prime_merged_fp16.pt --output-dir out/ed3_prime_ttt
python data/extended_data_figure_3/compare_domain_wins.py \
  --esmprime-tsv out/fig1/bcd_targets.tsv --default-ttt-tsv out/ed3_default_ttt/ttt_scores.tsv \
  --chainsaw-tsv chainsaw_640.tsv --output-dir out/ed3d
```

### Extended Data Table 1 (ProteinGym 217 DMS assays)
```bash
python data/extended_data_table_1/evaluate_proteingym.py \
  --proteingym-dir /path/to/ProteinGym --dms-data-dir /path/to/DMS_ProteinGym_substitutions \
  --base-weights esm2_t36_3B_UR50D.pt --contact-weights esm2_t36_3B_UR50D-contact-regression.pt \
  --adapter esmprime.pt --output-dir out/ed_table1
```

---

## 3. Notes

- **Runner parity**: Passing `--paper-mode ef-low640` / `cameo` reproduces archived ESMPrime runners (minor cross-GPU variation is expected in stock `fair-esm` FP16 Default ESMFold and BF16/diffusion ESMFold2 runs).
- **Scope**: Figure 4 (10 ablation/mixing/scaling adapters), Figure 3b–c and Extended Data Figure 2 (target-specific oracle adapters), and Extended Data Figure 1a (unclustered per-PR retention counts) are omitted because only the final `v1.0.0` general adapters and clustered representative library are released.
