# A shared whole-blood transcriptomic signature links ALS to rheumatoid arthritis

Analysis code for the paper *"A Shared Whole-Blood Transcriptomic Signature Links Amyotrophic Lateral Sclerosis to Rheumatoid Arthritis: A Controlled Cross-Disease Analysis with Pre-Registered Replication"* (Nursima Demirel, Department of Computer Engineering, Istanbul Arel University).

All input data are public: blood gene expression from the NCBI Gene Expression Omnibus (GEO) and GWAS risk-gene sets from the NHGRI-EBI GWAS Catalog.

## Data

| Role | Disease | GEO | Platform | Case / control |
|---|---|---|---|---|
| Discovery | ALS | GSE112676 | Illumina HT-12 v3 | 233 / 508 |
| Discovery | ALS | GSE112680 | Illumina HT-12 v4 | 164 / 137 |
| Discovery | Rheumatoid arthritis | GSE93272 | Affymetrix U133 Plus 2 | 232 / 43 |
| Discovery | SLE | GSE61635 | Affymetrix U133 Plus 2 | 99 / 30 |
| Replication | SLE (PBMC) | GSE50772 | Affymetrix U133 Plus 2 | 61 / 20 |
| Replication (pre-registered) | ALS | GSE234297 | RNA-seq | 96 / 48 |
| Replication (pre-registered) | ALS (PBMC) | GSE288704 | RNA-seq | 47 / 19 |
| Specificity | Alzheimer's disease | GSE63060 | Illumina HT-12 v3 | 145 / 104 |
| Specificity | Alzheimer's disease | GSE63061 | Illumina HT-12 v4 | 139 / 134 |
| Specificity | Parkinson's disease | GSE99039 | Affymetrix U133 Plus 2 | 205 / 233 |
| Specificity | Coeliac disease (PBMC) | GSE113469 | Illumina HT-12 v4 | 17 / 20 |

## Setup

```bash
pip install -r requirements.txt
bash download_data.sh          # downloads everything into ./data
```

## Pipeline and scripts

Run from the repository root. Scripts are in `src/`; intermediate files go to `out/`.

| Step | Script | What it does | Paper |
|---|---|---|---|
| 1. Preprocessing | `preprocess.py data out` | Reads GEO series matrices, labels cases/controls, maps probes to genes (one probe per gene), keeps the 11,985 genes common to all microarray sets → `out/studies.pkl`, `out/meta.pkl` | Fig. 2, Table II |
| 2. Shared genes vs. chance | `overlap_null.py out/studies.pkl 200` | Differential expression per disease, shared genes, three null models | Results: shared signature vs. chance |
| 3. Similarity & specificity | `similarity_specificity.py out/studies.pkl` | Genome-wide similarity between diseases (raw and cell-composition adjusted) | Table III, Fig. 3 |
| 4. Confounders | `covariates.py out/studies.pkl out/meta.pkl` | Age/sex adjustment, independent ageing signature | Results: confounders |
| 5. Pre-registered replication 1 | `validate_als_ra.py data out/studies.pkl` | ALS–RA similarity in the Australian whole-blood cohort | Table IV |
| 5b. Repeated samples | `dedup_check.py data out/studies.pkl out/meta.pkl` | One sample per RA patient | Results: pre-registered replication |
| 6. Pre-registered replication 2 | `validate_288704.py data/val2 out/studies.pkl out/shared_signature_genes.pkl out` | Same test in the Italian PBMC cohort (run after step 7) | Results: pre-registered replication |
| 7. Shared signature score | `comorbidity_score.py data out/studies.pkl out/meta.pkl out` | Per-person ALS–RA score, AUC in all cohorts, RA disease activity, ALS survival | Table V, Fig. 4 |
| 8. GWAS overlap | `gwas_overlap.py out/studies.pkl data/gwas/GWAS_Catalog_2023.txt out` | GWAS risk genes in the shared signature | Table VI, Fig. 5b |
| 9. Network & pathways | `network_pathways.py out/studies.pkl out/net` | STRING protein network, KEGG/Reactome enrichment (needs internet) | Results: biology |
| 10. Panel selection | `metaheur.py out/studies.pkl <seed>` (seeds 1–10), then `metaheur_stats.py .` | LASSO, classic ranking, GA, GA-LASSO, PSO, GWO, WOA, HHO | Table VII, Fig. 5a |
| 10b. Proposed method | `smtgp.py out/studies.pkl <seed>` (seeds 1–10), then `smtgp_stats.py` | Stable multi-task gene panel (group LASSO + stability selection + NSGA-II) | Table VII |
| 11. Classifier & SHAP | `shap_panel.py out/studies.pkl out/final` | Stacking (LR + RF + XGBoost) on the 8-gene LASSO panel, SHAP | Fig. 6 |
| 12. Exploratory | `transfer.py out/studies.pkl`, `validate_234297.py data out/studies.pkl src/transfer.py` | Cross-disease transfer model and LY96 (did not replicate) | Results: exploratory analyses |
| Figures | `fig_similarity.py data out/studies.pkl out/fig_similarity.pdf`, `fig_results.py data out/studies.pkl out/meta.pkl out/comorbidity_score.pkl out/gwas_overlap.csv out` | Paper figures | Figs. 3–5 |

### Key design choices

- **Control-referenced z-scores.** Each sample is expressed relative to the healthy controls of its own study, so laboratories and platforms become comparable.
- **No leakage.** Genes used to score a cohort are never chosen from that cohort's samples; panel selection uses training data only (70/30 split, 10 repetitions).
- **Specificity controls.** Alzheimer's, Parkinson's and coeliac disease test whether the signal is a generic "sick blood" signal.
- **Pre-registration.** Criteria for both independent cohorts were fixed in writing before those data were analysed.

## License

MIT
