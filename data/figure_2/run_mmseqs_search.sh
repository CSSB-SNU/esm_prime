#!/usr/bin/env bash
# Run direct query-coverage >= 0.80 MMseqs2 homology searches for Figure 2a-b.
#
# Usage:
#   bash run_mmseqs_search.sh <query.fa> <target_fasta_or_mmseqs_db> <out_alignments.tsv.gz> [threads] [split_memory_limit]
#
# Example (natural UniRef50 and designed 91.3M CATH library):
#   bash run_mmseqs_search.sh query.fa uniref50.fasta natural.alignments.tsv.gz 32 130G
#   bash run_mmseqs_search.sh query.fa cath_designs.fasta designed.alignments.tsv.gz 32 310G
set -euo pipefail
export LC_ALL=C

if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo "Usage: $0 <query.fa> <target_fasta_or_db> <out.alignments.tsv.gz> [threads=16] [split_memory_limit=64G]" >&2
    exit 2
fi

QUERY_FA="$1"
TARGET_SRC="$2"
OUT_GZ="$3"
THREADS="${4:-16}"
SPLIT_MEM="${5:-64G}"

export MMSEQS_NUM_THREADS="$THREADS"
OUT_DIR="$(dirname "$OUT_GZ")"
mkdir -p "$OUT_DIR"
WORK="$(mktemp -d "${OUT_DIR}/mmseqs_work.XXXXXX")"
trap 'rm -rf -- "$WORK"' EXIT

if [[ -f "${TARGET_SRC}.dbtype" ]]; then
    TARGET_DB="$TARGET_SRC"
else
    # Assign unique sequential IDs (>s1, >s2, ...) so designed records with shared headers stay distinct.
    awk '
      /^>/ { if (seq != "") { printf ">s%d\n%s\n", ++n, seq; seq="" } next }
      { gsub(/[[:space:]]/, ""); seq = seq $0 }
      END { if (seq != "") printf ">s%d\n%s\n", ++n, seq }
    ' "$TARGET_SRC" > "$WORK/target_unique.fa"
    mmseqs createdb "$WORK/target_unique.fa" "$WORK/target_db" --shuffle 0 --write-lookup 0 -v 2
    rm -f "$WORK/target_unique.fa"
    TARGET_DB="$WORK/target_db"
fi

mmseqs createdb "$QUERY_FA" "$WORK/query_db" --shuffle 0 -v 2
mmseqs search "$WORK/query_db" "$TARGET_DB" "$WORK/hits" "$WORK/tmp" \
    -s 7.5 -e 1e-10 --max-seqs 100000 -a 1 --alt-ali 0 -c 0.8 --cov-mode 2 \
    --threads "$THREADS" --split-memory-limit "$SPLIT_MEM" --split-mode 0 -v 3
mmseqs convertalis "$WORK/query_db" "$TARGET_DB" "$WORK/hits" "$WORK/hits.tsv" \
    --format-output query,target,evalue,bits,qstart,qend,tstart,tend,qaln,taln,qcov \
    --threads "$THREADS" -v 2

sort --parallel=4 -S 2G -T "$WORK" -k1,1 -k2,2 "$WORK/hits.tsv" | gzip -1 > "$WORK/sorted.tsv.gz"
mv "$WORK/sorted.tsv.gz" "$OUT_GZ"
echo "Wrote $OUT_GZ"
