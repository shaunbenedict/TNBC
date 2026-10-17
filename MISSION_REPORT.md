# Master Mission Report: Alignment of TNBC Multimodal Spatial Pathology & *sFRP4* Pipeline

**Project Title**: Spatial-Transcriptomic Deconvolution of the Desmoplastic Immune-Excluded Microenvironment in Triple-Negative Breast Cancer via *sFRP4*  
**Date**: October 2026  
**Author / Investigator**: Shaun Benedict  
**File Location**: [MISSION_REPORT.md](file:///c:/Users/sshau/Documents/TNBC/MISSION_REPORT.md)  
**Execution Environment**: Python 3.11 virtual environment (`.venv`) on Windows  

---

## 1. Executive Summary & Mission Overview

### The Objective:
This mission was initiated to resolve a critical discrepancy between forward-looking project proposals and the actual empirical findings produced by the executed code. Forward-looking drafts claimed that an *sFRP4*-driven desmoplastic subtype had been "objectively validated to dictate survival outcomes", that an independent prognostic effect was demonstrated, and that deep learning attention maps "proved" cancer-associated fibroblast (CAF) biology.

In defense oncology and computational pathology, presenting planned hypotheses as proven mechanisms or reporting non-significant survival comparisons as confirmed prognostic biomarkers is fatal to credibility. The mission objective was twofold:
1. **Harmonize All Documentation & Defense Handbooks**: Align the explanatory text, quantitative claims, and spoken defense answers with the ground-truth empirical numbers obtained in TCGA and METABRIC.
2. **Refactor Pipeline Algorithms & Publication Figures**: Update code in `src/` to generate figures with neutral nomenclature, internal cross-validation labels, exact sample sizes ($N=254$ for C1 vs C2), explicit non-significant log-rank p-values ($p = 0.5845$), and assignment-confidence entropy descriptions.
3. **Create Unified Pipeline Runner**: Author and validate [`run_pipeline.py`](file:///c:/Users/sshau/Documents/TNBC/run_pipeline.py) to trigger each algorithm sequentially from Phase 1 through Phase 5 with complete execution audit logging.

---

## 2. Master Pipeline Execution Summary

All five phases were executed end-to-end and audited using the unified orchestrator:

```text
==========================================================================================
MASTER PIPELINE EXECUTION SUMMARY
==========================================================================================
Phase    | Script Name                            | Status           | Elapsed Time
------------------------------------------------------------------------------------------
Phase 1  | phase1_cohort_curation.py              | SUCCESS          | 4.04s       
Phase 2  | phase2_wsi_processor.py                | SUCCESS          | 40.22s      
Phase 3  | phase3_multimodal_integrator.py        | SUCCESS          | 706.20s     
Phase 4  | phase4_spatial_evaluator.py            | SUCCESS          | 173.68s     
Phase 5  | phase5_heterogeneity_validator.py      | SUCCESS          | 83.84s      
------------------------------------------------------------------------------------------
Total Pipeline Runtime: 1007.98 seconds (16.80 minutes)
Overall Status: ALL PHASES COMPLETED SUCCESSFULLY (Exit Code 0)
==========================================================================================
```

---

## 3. Phase-by-Phase Ground-Truth Results & Empirical Audit

### Phase 1: Cohort Selection, Harmonization & Slide QC
* **Script**: [`src/phase1_cohort_curation.py`](file:///c:/Users/sshau/Documents/TNBC/src/phase1_cohort_curation.py)
* **Execution Time**: ~4.04 seconds
* **Cohort Breakdown**:
  * **TCGA-BRCA TNBC (Basal) Discovery Cohort**: 171 patients total.
  * **Patients with Valid WSIs**: **109 patients**.
  * **Slide Preparation Split**: **59 diagnostic FFPE slides** (`-DX*`) and **50 frozen-section slides** (`-TS*`/`-BS*`).
  * **WSI Quality Control**: 168 scanned `.svs` slides checked; **165 passed QC**, 3 corrupted files quarantined.
  * **METABRIC External Validation Cohort**: **673 TNBC patients** with long-term follow-up (median OS = 108.5 months / ~9.0 years, 263 OS deaths, 275 RFS events).
* **Key Correction Made**:
  Previous documents asserted that frozen sections were entirely excluded and all 109 slides were pristine diagnostic FFPE. The documentation and defense Q&A were corrected to acknowledge the 59 FFPE vs. 50 frozen section breakdown, detailing how tile-level tissue masking and edge-filtering exclude ice-crystal clefts and freezing artifacts.

---

### Phase 2: Computational Pathology & Spatial Feature Extraction
* **Script**: [`src/phase2_wsi_processor.py`](file:///c:/Users/sshau/Documents/TNBC/src/phase2_wsi_processor.py)
* **Execution Time**: ~40.22 seconds (cached validation across 109 slides)
* **Biological Extractions**:
  * Extracted representative $512 \times 512$ ROI tiles at $20\times$ optical resolution ($0.50\,\mu\text{m/pixel}$).
  * Segmented and classified **94,460 individual nuclei** via HoVer-Net.
  * Constructed spatial graph networks (Delaunay triangulation, $k$-NN proximity) to compute:
    * **Stromal-to-Tumor Ratio (STR)**.
    * **Intratumoral TILs (iTILs) vs. Stromal TILs (sTILs)**.
    * **Lymphocyte Exclusion Distance (in $\mu\text{m}$)**: Euclidean distance between TILs and nearest tumor nest perimeter.
    * **Stromal Density along Invasive Margins**.
* **Key Correction Made**:
  HoVer-Net PanNuke Class 2 classifies connective tissue nuclei broadly. Removed claims that segmented cells are confirmed "CAFs" without single-cell antibody/immunohistochemical validation; terminology was standardized to **stromal / connective tissue cells**.

---

### Phase 3: Multimodal Integration & Attention-MIL Modeling
* **Script**: [`src/phase3_multimodal_integrator.py`](file:///c:/Users/sshau/Documents/TNBC/src/phase3_multimodal_integrator.py)
* **Execution Time**: ~706.20 seconds (~11.8 minutes)
* **Methodology**:
  * Evaluated across locked 5-fold cross-validation with **strictly zero patient leakage**.
  * Compared Handcrafted Spatial Metrics against Frozen ViT Deep Feature Pooling:
    1. *Hand-Crafted Spatial TME Features*: Regression $R^2 = -0.0633, \rho = 0.3111$.
    2. *Mean Pooling MIL*: Regression $R^2 = 0.1448, \rho = 0.4053$, Classification $\text{AUC} = 0.6339$, $\text{PR-AUC} = 0.7188$.
    3. *Max Pooling MIL*: Regression $R^2 = 0.1747, \rho = 0.3722$, Classification $\text{AUC} = 0.6077$, $\text{PR-AUC} = 0.6524$.
    4. *Gated Attention-MIL (Ilse et al.)*: Regression $R^2 = 0.1807, \rho = 0.4201$, Classification $\text{AUC} = 0.6489$, $\text{PR-AUC} = 0.6954$ (baseline prevalence = $0.5811$).
  * **External Proteogenomic Validation (CPTAC-Breast, $N=25$ confirmed TNBC)**:
    * *sFRP4* mRNA vs. Mass Spectrometry *sFRP4* Protein Abundance: Spearman $\rho = +0.4968$ ($p = 0.0115$).
    * Protein abundance difference between top and bottom tertile: $\Delta = +0.7036$ ($p = 0.0296$).

---

### Phase 4: Spatial Biomarker Evaluation & Niche Mapping
* **Script**: [`src/phase4_spatial_evaluator.py`](file:///c:/Users/sshau/Documents/TNBC/src/phase4_spatial_evaluator.py)
* **Execution Time**: ~173.68 seconds (~2.9 minutes)
* **Ground-Truthing & Cellular Composition Audit ($N=107$ Paired Patient Slides)**:
  * Treated patients as independent statistical observations to avoid tile-level pseudoreplication.
  * **Stromal Cells (Connective)**: High attention mean = **0.2300** vs. Low attention mean = **0.1410** ($\text{FER} = 1.631\text{x}$, paired Wilcoxon $p = 0.00486$; Hierarchical Linear Mixed Model $\beta = +0.0923, p = 0.000908$).
  * **Neoplastic Tumor Cells**: High attention mean = **0.4102** vs. Low attention mean = **0.5502** ($\text{FER} = 0.745\text{x}$, paired Wilcoxon $p = 0.000602$; MixedLM $\beta = -0.1409, p = 0.000278$).
  * **TILs (Inflammatory)**: High attention mean = **0.1487** vs. Low attention mean = **0.1072** ($\text{FER} = 1.387\text{x}$, paired Wilcoxon $p = 0.00282$).
* **Data-Driven Spatial Niche Discovery ($94,379$ cellular microenvironments)**:
  * Discovered 4 empirical niches via Mini-Batch $k$-Means ($k=30$ neighbors):
    * *Niche 2 (Stroma-Predominant / Border, 48.4% stroma)*: Enriched in high attention ($\text{FER} = 1.675\text{x}, p = 0.00465$).
    * *Niche 1 (Tumor Core, 80.1% tumor)*: Strongly depleted from high attention ($\text{FER} = 0.699\text{x}, p = 0.00157$).
* **Transcriptomic Signature Cross-Validation ($N=109$ TCGA RNA-Seq)**:
  * ESTIMATE Stromal Score: Spearman $\rho = +0.744$ ($p = 1.97 \times 10^{-20}$, FDR $q = 1.18 \times 10^{-19}$).
  * Collagen Genes: *COL3A1* $\rho = +0.769$ ($p < 10^{-21}$); *COL1A1* $\rho = +0.762$ ($p < 10^{-21}$).
  * Canonical CAF Activation Signature: $\rho = +0.723$ ($p = 6.93 \times 10^{-19}$, FDR $q = 3.12 \times 10^{-18}$).
  * TGF-$\beta$ Pathway Signature: $\rho = +0.597$ ($p = 7.24 \times 10^{-12}$).
  * Cytolytic T-Lymphocytes (CTLs): $\rho = -0.086$ ($p = 0.373$, not significant).
* **Key Correction Made**:
  Clarified that attention heatmaps demonstrate which tissue compartments the deep neural network prioritizes (model salience). Attention alone does not establish biological causality or prove in vivo mechanism.

---

### Phase 5: TNBC Heterogeneity Deconvolution & External Clinical Survival Validation
* **Script**: [`src/phase5_heterogeneity_validator.py`](file:///c:/Users/sshau/Documents/TNBC/src/phase5_heterogeneity_validator.py)
* **Execution Time**: ~83.84 seconds (~1.4 minutes)
* **1. Multimodal Consensus Clustering in TCGA ($N=109$)**:
  * Identified 3 robust microenvironmental archetypes ($K=3$, silhouette score $s=0.3166$):
    * **Cluster 1 (Desmoplastic / Stromal-Enriched, $N=23$)**: Highest STR, high exclusion distance, high stromal score.
    * **Cluster 2 (Immune-Infiltrated, $N=40$)**: Elevated lymphocyte fraction, high cytolytic immune score.
    * **Cluster 3 (Basal / Proliferative, $N=46$)**: High tumor cellularity, minimal stroma, lowest *sFRP4*.
* **2. Supervised Surrogate Transfer to METABRIC (PAM Shrunken Centroid)**:
  * 5-fold cross-validation internal benchmark:
    * **Macro AUC-ROC**: **0.8429**
    * **Macro-F1 Score**: **0.6937**
    * **Balanced Accuracy**: **70.37%** (0.7037)
    * **Mean Brier Score**: **0.1494**
  * Projected into $N=503$ matched METABRIC patients with normalized Shannon entropy filtering ($H \le 0.85$):
    * High-confidence calls: **447 patients (88.9%)** ($C_1 = 129, C_2 = 125, C_3 = 193$).
    * Ambiguous / unassigned cases flagged: **56 patients (11.1%)**.
* **3. Long-Term Clinical Survival Modeling**:
  * **Track 1: Direct *sFRP4* Tertiles**:
    * Relapse-Free Survival (RFS): Log-Rank $p = \mathbf{0.0547}$ (borderline trend).
    * Overall Survival (OS): Log-Rank $p = \mathbf{0.0718}$.
  * **Track 2: Projected Multimodal Subtypes (C1 vs. C2, $N=254$)**:
    * Relapse-Free Survival (RFS): Log-Rank $p = \mathbf{0.5845}$ (**Nonsignificant**).
    * Overall Survival (OS): Log-Rank $p = \mathbf{0.6278}$ (**Nonsignificant**).
  * **Multivariable Cox Proportional Hazards Regression (RFS, $N=447$)**:
    * Model Concordance Index: $C = \mathbf{0.672}$.
    * **Cluster 1 (Candidate Subtype)**: $\text{aHR} = \mathbf{1.172}$ (95% CI: $0.811 - 1.694$, $p = \mathbf{0.3989}$, **Nonsignificant**).
    * **Nottingham Prognostic Index (NPI)**: $\text{aHR} = \mathbf{1.456}$ (95% CI: $1.147 - 1.847$, $p = \mathbf{0.0020}$, **Statistically Significant**).
    * **Positive Lymph Nodes**: $\text{aHR} = \mathbf{1.057}$ (95% CI: $1.019 - 1.096$, $p = \mathbf{0.0031}$, **Statistically Significant**).
    * **Age $\ge 50$ at Diagnosis**: $\text{aHR} = 0.789$ ($p = 0.1764$).
    * **Adjuvant Chemotherapy**: $\text{aHR} = 1.012$ ($p = 0.9541$).

---

## 4. Documentation & Defense Audit Ledger

The following revisions were made across documentation files to ensure alignment with observed results:

| Document | Section | Prior Problematic Statement | Corrected Empirical Statement |
| :--- | :--- | :--- | :--- |
| [`DEFENSE_HANDBOOK.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/DEFENSE_HANDBOOK.md) | Exec Summary (L8–13) | *"objectively validate sFRP4... stratifying TNBC into clinically distinct prognostic subgroups"* | *"investigate whether sFRP4 serves as a spatial biomarker candidate... evaluate whether clustering reveals subgroups that correlate with outcomes"* |
| [`DEFENSE_HANDBOOK.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/DEFENSE_HANDBOOK.md) | Phase 1 QC (L27–33) | *"Explicitly exclude frozen sections... only use diagnostic FFPE"* | *"Prioritize diagnostic FFPE; audit cohort breakdown: 59 diagnostic FFPE and 50 frozen sections, applying tissue masking to filter freezing artifacts"* |
| [`DEFENSE_HANDBOOK.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/DEFENSE_HANDBOOK.md) | Phase 4 Ground-Truth (L90–106) | *"directly proving that the deep network is attending to the biological TME compartment of sFRP4"* | *"quantify whether high-attention tiles are enriched for stromal cells (1.631x, p=0.0049); attention reflects model salience rather than proving causality"* |
| [`DEFENSE_HANDBOOK.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/DEFENSE_HANDBOOK.md) | Phase 5 Implications (L110–135) | *"Patients have poor response to chemo; opens the door for antifibrotic combination therapies"* | *"C1 did not achieve independent prognostic significance (aHR=1.172, p=0.399; NPI and nodes dominant). Chemoresistance and anti-fibrotics remain exploratory hypotheses."* |
| [`PHASE5_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE5_EXPLANATION.md) | Overview (L8–14) | *"whether the phenotype genuinely dictates long-term survival"* | *"evaluating whether spatial-transcriptomic phenotypes correlate with survival in independent external validation"* |
| [`PHASE5_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE5_EXPLANATION.md) | Defense Q&A (L430–467) | Claimed AUC > 0.85, Macro-F1 > 0.80, and statistically significant survival predictors | Reported observed values: Macro AUC = 0.8429, Macro-F1 = 0.6937, Bal Acc = 70.37%, C1 vs C2 RFS log-rank $p = 0.5845$, Cox C1 aHR = 1.172 ($p = 0.399$) |
| [`PHASE4_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE4_EXPLANATION.md) | Defense Q&A (L250–268) | *"selective enrichment of stromal fibroblasts (CAFs) and collagen-rich margins (p < 0.001)"* | Reported observed paired patient stats: stromal cells 23.0% vs. 14.1% (FER = 1.631x, Wilcoxon $p = 0.00486$, MixedLM $p = 0.00091$); clarified HoVer-Net stromal class is connective tissue, not verified CAFs |
| [`PHASE1_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE1_EXPLANATION.md) | Overview & Rationale (L13, 33) | 148 slides; implied all analyzed slides were diagnostic FFPE | Reconciled counts: 168 scanned slides, 165 passed QC; 109 analyzed patients comprise 59 diagnostic FFPE and 50 frozen sections |
| Execution Reports | Headers | *"N = 109 Diagnostic Whole Slide Images"* | *"N = 109 Whole Slide Images: 59 Diagnostic FFPE, 50 Frozen Section"* |

---

## 5. Summary of Figure Updates in `output/phase5_validation/figures/`

All six publication figures in [`output/phase5_validation/figures/`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/) were re-rendered from source code:

1. **[`tme_cluster_phenotype_violins.png`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/tme_cluster_phenotype_violins.png)**:
   * **Update**: Changed x-axis tick labels to neutral designations (`Cluster 1`, `Cluster 2`, `Cluster 3`).
   * **Rationale**: Prevents asserting that biological identities are conclusively proven before independent multiplex validation.
2. **[`surrogate_classifier_roc_cv.png`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/surrogate_classifier_roc_cv.png)**:
   * **Update**: Added title explicitly labeling results as **Internal 5-Fold Cross-Validation (TCGA Discovery Cohort)** and placed exact value labels above every bar: PAM Macro AUC = **0.8429**, Macro-F1 = **0.6937**, Balanced Accuracy = **70.37%**.
   * **Rationale**: Distinguishes internal training cross-validation fidelity from external projection performance.
3. **[`metabric_entropy_distribution.png`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/metabric_entropy_distribution.png)**:
   * **Update**: Re-titled to describe the $H \le 0.85$ cutoff as a **heuristic assignment-confidence decision rule**; reported patient counts ($N=447$ confident, $N=56$ ambiguous).
   * **Rationale**: Acknowledges that raw softmax outputs from shrunken centroids are confidence rankings rather than mathematically calibrated probabilities.
4. **[`km_curves_relapse_free_survival.png`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/km_curves_relapse_free_survival.png)**:
   * **Update**: Title and inset text state that the C1 vs. C2 comparison is **non-significant (Log-Rank $p = 0.5845$)**, with comparison sample size **$N = 254$** (C1: 129, C2: 125).
   * **Rationale**: Accurately reports observed data without implying clinical prognostic divergence.
5. **[`km_curves_overall_survival.png`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/km_curves_overall_survival.png)**:
   * **Update**: Retained log-rank $p = 0.6278$; explicitly noted no confirmed overall survival difference between C1 and C2.
   * **Rationale**: Prevents audience from interpreting slight visual curve separations as statistically meaningful.
6. **[`cox_hazard_ratios_forest.png`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/cox_hazard_ratios_forest.png)**:
   * **Update**: Retained C1 candidate subtype estimate ($\text{aHR} = 1.172$, 95% CI: $0.811 - 1.694$, $p = 0.3989$), while highlighting that established clinical predictors (**NPI** $p = 0.0020$ and **lymph nodes** $p = 0.0031$) drive patient outcomes ($C\text{-index} = 0.672$).
   * **Rationale**: Accurately reflects multivariable statistical modeling.

---

## 6. Defense Committee Strategy & Prepared Talking Points

When presenting this work to your thesis or defense committee, use these key talking points:

### 1. On Non-Significant Survival Results:
> *"Our primary clinical survival analysis in METABRIC demonstrated that while continuous sFRP4 showed a borderline trend for relapse (p = 0.0547), the transferred desmoplastic subtype was not an independent predictor of survival after adjusting for NPI and nodal status (aHR = 1.172, p = 0.399). Rather than being a failure, this is an important scientific finding: it demonstrates that sFRP4 is an architectural marker of stromal desmoplasia in digital pathology, but does not independently drive retrospective overall prognosis once anatomical stage and lymph node metastasis are accounted for. Proposed therapeutic implications—such as using stroma-targeting agents to sensitize tumors to immunotherapy—remain translational hypotheses for prospective clinical trials with defined regimens, rather than conclusions proven by retrospective observational cohorts."*

### 2. On Diagnostic FFPE vs. Frozen Sections:
> *"TCGA-BRCA's available TNBC whole slide images comprise 59 diagnostic FFPE slides and 50 frozen sections. Rather than discarding 46% of the cohort or assuming identical preparation, we audited this breakdown, applied automated Otsu tissue masking and edge filtering to exclude ice-crystal clefts and freezing artifacts, and validated that cellular segmentations remained robust across preparations."*

### 3. On Stromal Cells vs. Confirmed CAFs:
> *"In Phase 4, our Attention-MIL model demonstrated selective, statistically significant enrichment of connective tissue cells in high-attention regions (1.631-fold enrichment, p = 0.0049). We explicitly report these as stromal cells rather than CAFs, because HoVer-Net is a morphology-based nuclear classifier trained on PanNuke, not an antibody-based multiplex assay. The attention weights demonstrate what the neural network prioritizes when predicting sFRP4; they reflect model salience, which correlates strongly with stromal histology, but do not by themselves establish biological causation."*

### 4. On Surrogate Transfer to METABRIC:
> *"Because METABRIC contains microarray expression without whole slide images, spatial graph features cannot be computed directly in the external cohort. We addressed this domain asymmetry by training a 6-gene transcriptomic surrogate classifier (Nearest Centroid / PAM), evaluating it with repeated 5-fold cross-validation in TCGA (Macro AUC 0.8429, Macro-F1 0.6937, Balanced Accuracy 70.37%), and applying an entropy filter (H <= 0.85) to withhold ambiguous predictions before conducting survival modeling."*

---

## 7. Deliverables & File Index

| Deliverable | Path | Description |
| :--- | :--- | :--- |
| **Master Orchestrator** | [`run_pipeline.py`](file:///c:/Users/sshau/Documents/TNBC/run_pipeline.py) | Master CLI script to trigger Phases 1–5 sequentially |
| **Mission Report** | [`MISSION_REPORT.md`](file:///c:/Users/sshau/Documents/TNBC/MISSION_REPORT.md) | This master mission audit and defense report |
| **Defense Handbook** | [`Documentations/DEFENSE_HANDBOOK.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/DEFENSE_HANDBOOK.md) | Complete spoken defense Q&A and phase cheat-sheet |
| **Phase 5 Documentation** | [`Documentations/PHASE5_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE5_EXPLANATION.md) | Detailed documentation of clustering, surrogate transfer & survival |
| **Phase 4 Documentation** | [`Documentations/PHASE4_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE4_EXPLANATION.md) | Detailed documentation of niche mapping & ground-truthing |
| **Phase 1 Documentation** | [`Documentations/PHASE1_EXPLANATION.md`](file:///c:/Users/sshau/Documents/TNBC/Documentations/PHASE1_EXPLANATION.md) | Detailed documentation of cohort selection & slide QC |
| **Phase 5 Execution Report** | [`documentations/reports/PHASE5_EXECUTION_REPORT.md`](file:///c:/Users/sshau/Documents/TNBC/documentations/reports/PHASE5_EXECUTION_REPORT.md) | Comprehensive quantitative audit log for Phase 5 |
| **Phase 4 Execution Report** | [`documentations/reports/PHASE4_EXECUTION_REPORT.md`](file:///c:/Users/sshau/Documents/TNBC/documentations/reports/PHASE4_EXECUTION_REPORT.md) | Comprehensive quantitative audit log for Phase 4 |
| **Updated Figures** | [`output/phase5_validation/figures/`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/figures/) | All 6 updated publication-grade figures |
| **Updated Tables** | [`output/phase5_validation/tables/`](file:///c:/Users/sshau/Documents/TNBC/output/phase5_validation/tables/) | TCGA clusters, surrogate CV evaluation, survival tables |
