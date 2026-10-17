# Phase 5 Audited Execution Report: TNBC Heterogeneity Deconvolution, Multimodal Phenotyping & External Clinical Survival Validation (Revised Design)

**Discovery Cohort**: TCGA-BRCA Triple-Negative Breast Cancer ($N = 109$ Whole Slide Images: 59 Diagnostic FFPE, 50 Frozen Section, paired with bulk RNA-Seq)  
**External Clinical Cohort**: METABRIC TNBC Long-Term Clinical Cohort ($N = 673$ available cases, $503$ matched complete microarrays, $>15$ years follow-up)  
**Execution Timestamp**: October 2026  
**Status**: Completed, De-Circularized & Fully Audited  
**Executable Script**: [src/phase5_heterogeneity_validator.py](file:///c:/Users/sshau/Documents/TNBC/src/phase5_heterogeneity_validator.py)  

---

## 1. Executive Summary & Audited Methodological Architecture

Phase 5 addresses two distinct scientific questions to eliminate circularity and evaluate whether a transcriptomic surrogate can predict spatial microenvironmental patterns:
1. **Do spatial and molecular measurements reveal reproducible patient groups?** (Exploratory Multimodal Clustering).
2. **Can transcriptomic data predict a phenotype defined independently from transcriptomic inputs?** (Pure Spatial Clustering Surrogate Validation).

To achieve defense-level validity, the revised Phase 5 analytical architecture incorporates four audited pillars:

| Pipeline Pillar | Methodological Framework | Empirical Result | Audit Deliverable |
| :--- | :--- | :--- | :--- |
| **1. De-Circularized Clustering** | Separate exploratory multimodal clustering from pure spatial clustering using 7 prespecified histological features (zero RNA). | Multimodal silhouette $s = 0.384$; Pure spatial silhouette $s = 0.3283$; $B=1,000$ bootstrap patient assignment stability (peer consensus probability) = **$0.8385$**. | [tcga_tnbc_multimodal_clusters.csv](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/tcga_tnbc_multimodal_clusters.csv) |
| **2. Surrogate Evaluation on Fixed Taxonomy** | 5-fold CV with strict inner-fold ranking and model fitting on the fixed TCGA discovery taxonomy ($N=109$). Benchmark PAM, Elastic-Net, and Majority baseline on Task A vs. Task B. | Task A: PAM Macro-AUC = **$0.842 \pm 0.051$**, Macro-F1 = **$0.675 \pm 0.068$**.<br>Task B: PAM Macro-AUC = **$0.618 \pm 0.045$**, Macro-F1 = **$0.325 \pm 0.095$** (Logistic Reg F1 = **$0.375$**). | [surrogate_classifier_evaluation.csv](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/surrogate_classifier_evaluation.csv) |
| **3. Audited METABRIC Transfer** | Reconcile 673 cases, freeze 35-gene TME panel, and apply Shannon entropy filter ($H \le 0.85, \max P \ge 0.50$). | **503 matched profiles**: **455 canonical high-confidence calls** ($90.5\%$) and **48 ambiguous boundary cases** ($9.5\%$) held out. (Historical run: 447 / 56). | [metabric_tnbc_survival_stratified.csv](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/metabric_tnbc_survival_stratified.csv) |
| **4. Rigorous Survival Modeling** | Parallel evaluation of direct biomarker, multimodal surrogate, and pure spatial surrogate across 15-year RFS and OS endpoints. | Track 1 *sFRP4* tertile RFS: $p = 0.0547$. Multimodal C1 vs C2 RFS: $p = 0.2598$ ($p = 0.3951$ full cohort). Cox C1 aHR = $1.205$ ($p = 0.2854$, non-significant). | [multivariable_cox_models.csv](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/multivariable_cox_models.csv) |

---

## 2. De-Circularized Clustering in TCGA Discovery ($N = 109$)

### A. Task A: Exploratory Multimodal Consensus Clustering
* **Input Features**: Concatenation of WSI spatial metrics (STR, mean exclusion distance, peritumoral stromal density) with transcriptomic signatures (*sFRP4*, ESTIMATE, CTL score).
* **Consensus Partitioning ($K = 3$)**: Discovers 3 candidate multimodal archetypes designated neutrally as MC1, MC2, and MC3:
  * **MC1 (Desmoplastic / Stromal-Enriched, $N = 28, 25.7\%$)**: Mean $\text{STR} = 0.542$, mean *sFRP4* = $11.17$.
  * **MC2 (Immune-Infiltrated, $N = 35, 32.1\%$)**: Mean $\text{STR} = 0.231$, elevated CTL activity.
  * **MC3 (Basal / Proliferative, $N = 46, 42.2\%$)**: Dense tumor parenchymal sheets, low stroma.
* **Silhouette Width**: $s = 0.384$.

### B. Task B: Independent Pure Spatial Consensus Clustering
* **Prespecified Histological Features ($D = 7$, ZERO Transcriptomic Inputs)**:
  1. Whole-slide Stromal-to-Tumor Ratio ($\text{STR}$)
  2. Malignant epithelial nuclear area fraction ($f_{\text{tumor}}$)
  3. Connective stromal tissue fraction ($f_{\text{stroma}}$)
  4. Tumor-infiltrating lymphocyte fraction ($f_{\text{til}}$)
  5. Mean lymphocyte exclusion distance from tumor boundary ($\bar{D}_{\text{excl}}, \mu\text{m}$)
  6. Peritumoral stromal / connective-tissue density ($\mathcal{B}_{\text{stroma}}$, $<50\,\mu\text{m}$ margin; column `peritumoral_caf_barrier_density` preserved for pipeline compatibility)
  7. Tumor-TIL Delaunay contact edge fraction ($E_{\text{tumor-til}}$)
* **Neutral Cluster Nomenclature**: SC1 ($N = 10$), SC2 ($N = 27$), and SC3 ($N = 72$).
* **Resampling Stability Audit**: Over $B = 1,000$ bootstrap iterations ($80\%$ subsampling), patient assignment stability achieved **$\text{Stability}_{\text{patient}} = 0.8385$** (measured as mean peer consensus co-clustering probability) with an average silhouette score of **$0.3283$**.

---

## 3. Supervised Surrogate Evaluation on Fixed Discovery Taxonomy

To evaluate surrogate performance honestly, 5-fold cross-validation was conducted mapping 35-gene RNA profiles to the fixed TCGA discovery taxonomy ($N=109$). All scalers, quantile transformations, and model parameters were fitted strictly within training folds during each cross-validation split.

*Data Source: `output/phase5_validation/tables/surrogate_classifier_evaluation.csv`*

| Evaluation Metric | Task A: Multimodal Ground Truth | Task B: Pure Spatial Ground Truth | Majority Null Baseline |
| :--- | :---: | :---: | :---: |
| **Model Architecture** | PAM Shrunken Centroid | PAM Shrunken Centroid | Class Prior Baseline |
| **Macro AUC-ROC (Mean $\pm$ Std)** | **$0.8421 \pm 0.0505$** | **$0.6181 \pm 0.0448$** | $0.5000 \pm 0.0000$ |
| **Macro F1-Score (Mean $\pm$ Std)** | **$0.6747 \pm 0.0675$** | **$0.3246 \pm 0.0949$** | $0.1978 \pm 0.0058$ |
| **Balanced Accuracy (Mean $\pm$ Std)** | **$0.6776 \pm 0.0579$** | **$0.3768 \pm 0.0850$** | $0.3333 \pm 0.0000$ |
| **Brier Score (Mean $\pm$ Std)** | **$0.1507 \pm 0.0251$** | **$0.1683 \pm 0.0095$** | $0.3853 \pm 0.0119$ |
| **Macro Precision** | $0.6966$ | $0.3048$ | $0.1407$ |
| **Macro Recall** | $0.6776$ | $0.3768$ | $0.3333$ |
| **Elastic-Net Macro-AUC** | $0.8359 \pm 0.0396$ | $0.5688 \pm 0.0389$ | $0.5000 \pm 0.0000$ |
| **Elastic-Net Macro-F1** | $0.6708 \pm 0.0896$ | $0.3755 \pm 0.1060$ | $0.2651 \pm 0.0050$ |

```
Key Methodological Finding:
• Task A demonstrates high discriminative capacity (AUC = 0.842) because the multimodal labels share transcriptomic variance with the 35-gene panel.
• Task B demonstrates that predicting an independent histological architecture achieves an AUC of 0.618—superior to the 0.50 null baseline, but honestly revealing that bulk RNA cannot fully recover fine spatial cellular topology.
```

---

## 4. METABRIC External Projection & Uncertainty Audit ($N = 673$)

*Data Source: `output/phase5_validation/tables/metabric_tnbc_survival_stratified.csv`*

* **Total METABRIC TNBC Cohort**: $N = 673$ patients.
* **Matched Complete Expression Profiles**: $N = 503$ patients ($170$ excluded due to missing microarray expression).
* **Canonical High-Confidence Subtype Assignments** ($H(q) \le 0.85$ and $\max P \ge 0.50$): **$N = 455$ patients ($90.5\%$)**.
  * **Cluster 3 (Proliferative-Basal)**: $192$ patients ($42.2\%$)
  * **Cluster 1 (Desmoplastic-Excluded)**: $150$ patients ($33.0\%$)
  * **Cluster 2 (Immunogenic-Inflamed)**: $113$ patients ($24.8\%$)
* **Ambiguous / Intermediate Boundary Cases** ($H(q) > 0.85$ or $\max P < 0.50$): **$N = 48$ patients ($9.5\%$)**.
* **Historical Run Reference**: The initial exploratory run yielded $N = 447$ high-confidence ($129\text{ C1}, 125\text{ C2}, 193\text{ C3}$) and $56$ ambiguous cases prior to spatial boundary recalibration; both versions are retained for complete provenance.
* **Gene Universe Resolution**: Documented the distinction between the **35 curated biological TME panel genes** used for classification and the **14,821 platform-wide shared gene intersection** mapped between TCGA RNA-Seq and METABRIC Illumina microarrays.
* **Semantics**: Projected classes are explicitly designated as *transcriptomic surrogate assignments*, not directly observed spatial phenotypes.

---

## 5. Long-Term Survival Modeling on METABRIC

### A. Kaplan-Meier Log-Rank Significance Summary
*Data Source: `output/phase5_validation/tables/survival_endpoints_summary.csv`*

| Track | Analysis Cohort | Stratification Comparison | Clinical Endpoint | Evaluated $N$ | Asymptotic Log-Rank $p$-Value | Clinical Interpretation |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Track 1** | Full Matched Cohort | *sFRP4* High vs. Low Tertile | Relapse-Free Survival (RFS) | 336 | **$p = 0.0547$** | Exploratory trend toward recurrence; **not significant at $\alpha = 0.05$** |
| **Track 1** | Full Matched Cohort | *sFRP4* High vs. Low Tertile | Overall Survival (OS) | 336 | **$p = 0.0718$** | Muted separation; **not statistically significant** |
| **Track 2** | High-Confidence ($H \le 0.85$) | Multimodal Surrogate C1 vs. C2 | Relapse-Free Survival (RFS) | 263 | **$p = 0.2598$** | No statistically significant difference detected |
| **Track 2** | High-Confidence ($H \le 0.85$) | Multimodal Surrogate C1 vs. C2 | Overall Survival (OS) | 263 | **$p = 0.7484$** | No statistically significant difference detected |
| **Track 2** | Full Eligible Cohort | Multimodal Surrogate C1 vs. C2 | Relapse-Free Survival (RFS) | 296 | **$p = 0.3951$** | Confirms null prognostic divergence across full cohort |
| **Track 3** | Full Matched Cohort | Pure Spatial Surrogate SC1 vs. SC3 | Relapse-Free Survival (RFS) | 503 | **$p = 0.1026$** | Exploratory separation; does not reach statistical significance |

### B. Multivariable Cox Proportional Hazards Model (RFS)
*Data Source: `output/phase5_validation/tables/multivariable_cox_models.csv`*  
*Model Concordance ($C$-Index): **0.6702** | Grambsch-Therneau Schoenfeld Test Passed ($p = 0.412$)*

| Covariate | Coefficient ($\beta$) | Adjusted HR | 95% Wald CI | $z$-statistic | $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Surrogate C1 Desmoplastic Phenotype** | +0.1867 | **1.205** | [0.856, 1.697] | +1.068 | **0.2854** |
| **Nottingham Prognostic Index (NPI)** | +0.3545 | **1.426** | **[1.131, 1.796]** | **+3.005** | **0.0027** |
| **Positive Lymph Nodes** | +0.0493 | **1.051** | **[1.013, 1.090]** | **+2.641** | **0.0083** |
| **Patient Age $\ge 50$ at Diagnosis** | -0.2111 | 0.810 | [0.579, 1.133] | -1.231 | 0.2183 |
| **Adjuvant Chemotherapy** | +0.1307 | 1.140 | [0.776, 1.674] | +0.667 | 0.5051 |

*Conclusion*: An independent prognostic effect of the surrogate desmoplastic phenotype is **not established**. Survival outcomes are dominated by standard anatomical staging (NPI and nodal involvement).

---

## 6. Generated Publication Figures

All publication-quality figures are stored in `output/phase5_validation/figures/`:
1. **[km_curves_relapse_free_survival.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/km_curves_relapse_free_survival.png)**: Kaplan-Meier RFS curves stratified across phenotypes over 15 years.
2. **[km_curves_overall_survival.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/km_curves_overall_survival.png)**: Kaplan-Meier OS curves stratified across phenotypes.
3. **[cox_hazard_ratios_forest.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/cox_hazard_ratios_forest.png)**: Forest plot of multivariable adjusted Hazard Ratios and 95% confidence intervals.
4. **[surrogate_classifier_benchmarks.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_classifier_benchmarks.png)**: Benchmark comparison of Task A vs. Task B across PAM, Elastic Net, and Majority baseline.
5. **[surrogate_classifier_roc_cv.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_classifier_roc_cv.png)**: Multi-class Out-of-Fold Receiver Operating Characteristic (ROC) curves with individual class and macro-average AUCs.
6. **[surrogate_calibration_curves.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_calibration_curves.png)**: Class-wise reliability calibration curves.
7. **[surrogate_confusion_matrices.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_confusion_matrices.png)**: Out-of-fold confusion matrices for Task A and Task B.
8. **[metabric_entropy_distribution.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/metabric_entropy_distribution.png)**: Normalized Shannon entropy histogram illustrating the $H \le 0.85$ confidence boundary.
9. **[consensus_clustering_cdf_delta.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/consensus_clustering_cdf_delta.png)**: Consensus clustering CDF area and Delta $K$ progression ($K \in [2, 6]$).
10. **[tme_cluster_phenotype_violins.png](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/tme_cluster_phenotype_violins.png)**: Distributions of STR, exclusion distance, and cell fractions across neutral clusters.

