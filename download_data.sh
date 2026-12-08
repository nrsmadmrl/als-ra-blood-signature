#!/usr/bin/env bash
# Download all public input data into ./data
set -euo pipefail
mkdir -p data/val data/val2 data/gwas out
GEO=https://ftp.ncbi.nlm.nih.gov/geo
series() { local g=$1; echo "${g:0:${#g}-3}nnn"; }

# 9 microarray series (series matrix files)
for g in GSE112676 GSE112680 GSE93272 GSE61635 GSE50772 GSE63060 GSE63061 GSE99039 GSE113469; do
  curl -fsSL -o data/${g}_series_matrix.txt.gz $GEO/series/$(series $g)/$g/matrix/${g}_series_matrix.txt.gz
done
# platform annotation files
for p in GPL6947 GPL10558 GPL570; do
  curl -fsSL -o data/$p.annot.gz $GEO/platforms/$(series $p)/$p/annot/$p.annot.gz
done
# independent ALS cohort 1 (Australia, whole-blood RNA-seq)
curl -fsSL -o data/val/GSE234297_gene_raw_counts.txt.gz $GEO/series/GSE234nnn/GSE234297/suppl/GSE234297_gene_raw_counts.txt.gz
curl -fsSL -o data/val/GSE234297_series_matrix.txt.gz  $GEO/series/GSE234nnn/GSE234297/matrix/GSE234297_series_matrix.txt.gz
# independent ALS cohort 2 (Italy, PBMC RNA-seq) + NCBI gene info for Ensembl -> symbol
curl -fsSL -o data/val2/GSE288704_All_norm_counts.tsv.gz $GEO/series/GSE288nnn/GSE288704/suppl/GSE288704_All_norm_counts.tsv.gz
curl -fsSL -o data/val2/GSE288704_series_matrix.txt.gz   $GEO/series/GSE288nnn/GSE288704/matrix/GSE288704_series_matrix.txt.gz
curl -fsSL -o data/val2/Homo_sapiens.gene_info.gz https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz
# GWAS Catalog gene sets (Enrichr library)
curl -fsSL -o data/gwas/GWAS_Catalog_2023.txt "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GWAS_Catalog_2023"
echo "done"
