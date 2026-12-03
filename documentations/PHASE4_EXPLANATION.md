# Phase 4: Spatial Biomarker Evaluation, Niche Mapping & Mechanistic Validation

---

## 1. Phase Overview & Objectives

While Phase 3 established the statistical and deep learning link between whole slide images (WSIs) and continuous *sFRP4* mRNA expression, **Phase 4 provides the spatial biological ground truth and mechanistic validation**. 

In translational computational pathology, machine learning models frequently suffer from "Clever Hans" failure modes—learning non-biological shortcuts such as slide preparation artifacts, glass margins, pen marks, or red blood cell pooling. Phase 4 mathematically interrogates the foundation representations and attention weights ($a_i$) to answer a fundamental biological question:
> **"Does the multimodal model attend to the exact cellular microenvironment where *sFRP4* operates—specifically, desmoplastic cancer-associated fibroblasts (CAFs) and physical immune exclusion barriers?"**

```
Phase 3 Patch Attention Weights (109 WSIs, *.parquet)
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  Phase 4: Spatial Biomarker Evaluation & Niche Mapping      │
├──────────────────────────────┬──────────────────────────────┤
│ 1. Continuous WSI Heatmaps   │ 2. Histological Ground-Truth │
│ • 2D Spatial Gaussian Kernel │ • High vs. Low Attention     │
│ • Full-Resolution Alignment  │ • HoVer-Net Cell Enrichment  │
├──────────────────────────────┼──────────────────────────────┤
│ 3. Cellular Niche Discovery  │ 4. Molecular Signatures      │
│ • k-NN Microenvironment Clust│ • ESTIMATE Stromal/Immune    │
│ • Desmoplastic Barrier Niches│ • CAF, TGF-β & EMT Pathways  │
└──────────────────────────────┴──────────────────────────────┘
                        │
                        ▼
output/phase4_niche_evaluation/ (Heatmaps, Tables & Deliverables)
```

### Core Objectives:
1. **WSI Attention Heatmap Reconstruction**:
   * Project patch-level attention weights $a_i \in [0, 1]$ onto original gigapixel tissue coordinates $(x, y)$.
   * Apply spatial 2D Gaussian kernel smoothing and normalized alpha-blending to generate continuous, high-resolution attention heatmaps across all 109 diagnostic slides.
2. **Histological Ground-Truthing of High-Attention Tiles**:
   * Intersect spatial patch attention distributions with Phase 2 instance nuclear classifications (HoVer-Net: neoplastic, stromal, TIL, dead, epithelial).
   * Quantify cellular composition across attention tiers ($a_i \ge 90\text{th percentile}$ [High] vs. $a_i \le 10\text{th percentile}$ [Low]).
   * Statistically test for **fibroblast/CAF enrichment**, **stromal expansion**, and **lymphocyte entrapment** in high-attention hotspots (Mann-Whitney $U$, Odds Ratios, Cohen's $d$).
3. **Spatial Cellular Niche Discovery & Architecture Mapping**:
   * Construct local cellular neighborhood vectors using $k$-nearest neighbor ($k=30$) graph spheres around cell centroids.
   * Cluster cellular microenvironments into recurrent histological niches:
     * *Niche 1: Desmoplastic CAF Encapsulation Barrier*
     * *Niche 2: Stroma-Trapped Immune Compartment (sTIL-Rich)*
     * *Niche 3: Invasive Tumor-Stroma Interface*
     * *Niche 4: Epithelial Parenchymal Core*
   * Measure spatial co-localization between high-attention patches and the desmoplastic barrier niche.
4. **Biological Cross-Validation with Transcriptomic Signatures**:
   * Correlate continuous *sFRP4* expression against established bulk RNA-Seq gene signatures in TCGA-BRCA:
     * **ESTIMATE Algorithm**: Stromal Score, Immune Score, and ESTIMATE Tumor Purity.
     * **Canonical CAF Markers**: *ACTA2* ($\alpha$-SMA), *FAP*, *COL1A1*, *COL3A1*, *VIM*, *PDGFRB*.
     * **Pro-Fibrotic & Immunosuppressive Pathways**: Hallmark Epithelial-Mesenchymal Transition (EMT), TGF-$\beta$ signaling (*TGFB1*, *TGFBR2*, *SMAD3*).
     * **Immune Checkpoints & T-Cell Exclusion**: *CD8A*, *CD4*, *PDCD1* (PD-1), *CD274* (PD-L1), *CTLA4*, and cytotoxic T-lymphocyte (CTL) exclusion scores.
5. **Harmonized Output Architecture & Artifact Generation**:
   * High-resolution spatial heatmap image overlays (`output/phase4_niche_evaluation/heatmaps/*.png`).
   * Cellular composition enrichment table (`output/phase4_niche_evaluation/niche_enrichment_analysis.csv`).
   * Transcriptomic signature correlation matrix (`output/phase4_niche_evaluation/gene_signature_correlations.csv`).
   * Spatial neighborhood niche profiles (`output/phase4_niche_evaluation/spatial_niche_profiles.csv`).
   * Complete Phase 4 execution audit (`output/phase4_niche_evaluation/phase4_execution_summary.json`).

---

## 2. Biological & Pathology Rationale

### A. The Challenge of "Black Box" Computational Pathology
* A deep neural network trained on Whole Slide Images can easily achieve a high AUC or $R^2$ for the wrong biological reasons. For instance, slides with higher tumor cellularity or larger tissue fragments might correlate spuriously with higher expression simply due to sample processing variables.
* **Phase 4 serves as the scientific jury**: We reject black-box opacity by explicitly requiring the model to "show its work." If the network predicts that a patient has elevated *sFRP4* because it identified dense collagen fibers, activated myofibroblasts, and excluded lymphocytes, the model is scientifically sound. If it attends to background adipose tissue or tissue folds, the model must be penalized.

### B. The Biology of the *sFRP4* Desmoplastic Barrier
* Secreted Frizzled-Related Protein 4 (*sFRP4*) contains a cysteine-rich domain (CRD) homologous to Wnt frizzled receptors, functioning as a non-enzymatic decoy antagonist of canonical and non-canonical Wnt signaling.
* While classical oncology viewed *sFRP4* primarily as an epithelial tumor suppressor, single-cell RNA sequencing (scRNA-Seq) demonstrates that in aggressive breast carcinomas, *sFRP4* is almost exclusively synthesized by **activated myofibroblastic Cancer-Associated Fibroblasts (myCAFs)**.
* myCAFs deposit abundant fibrillar collagen (Collagen I and III), crosslink extracellular matrix (ECM) proteins via lysyl oxidase (LOX), and generate physical tissue tension through $\alpha$-smooth muscle actin (*ACTA2*).
* **The Spatial Exclusion Hypothesis**:

  $$
  \text{Elevated } sFRP4 \implies \text{Activated myCAFs} \implies \text{Dense Collagen Sheath} \implies \text{Mechanical Exclusion of Cytotoxic T Cells}
  $$

* Phase 4 directly tests this hypothesis by mapping whether high-attention regions coincide with the invasive tumor margin where fibroblasts form dense cellular cuffs around malignant nests.

---

## 3. Mathematical Formulations & Spatial Algorithms

### 1. Spatial Continuous Heatmap Reconstruction

For a slide $\mathcal{S}$, let $\mathcal{P} = \{(\mathbf{c}_1, a_1), (\mathbf{c}_2, a_2), \dots, (\mathbf{c}_N, a_N)\}$ denote the set of $N$ extracted patches, where $\mathbf{c}_i = (x_i, y_i) \in \mathbb{R}^2$ represents the patch centroid coordinates in baseline level-0 pixels, and $a_i \in [0, 1]$ represents the normalized Gated Attention weight:

$$
\sum_{i=1}^N a_i = 1
$$

To reconstruct a continuous spatial intensity field $I(x, y)$ that accounts for patch overlap and biological smoothing across tissue:

#### A. Spatial Normalization & Min-Max Rescaling:
Because $\sum a_i = 1$, the raw magnitude of $a_i$ depends inversely on bag size $N$. We compute the within-slide percentile rank $\tilde{a}_i$:

$$
\tilde{a}_i = \frac{\text{rank}(a_i) - 1}{N - 1} \in [0, 1]
$$

#### B. 2D Gaussian Kernel Smoothing:
The continuous heatmap intensity at any tissue coordinate $\mathbf{x} = (x, y)$ is formulated as a kernel density weighted interpolation:

$$
I(\mathbf{x}) = \frac{\sum_{i=1}^N \tilde{a}_i \cdot \exp\left( - \frac{\|\mathbf{x} - \mathbf{c}_i\|_2^2}{2 \sigma^2} \right)}{\sum_{i=1}^N \exp\left( - \frac{\|\mathbf{x} - \mathbf{c}_i\|_2^2}{2 \sigma^2} \right)}
$$

Where:
* $\sigma$ is the spatial bandwidth parameter, set proportional to half the patch stride ($256$ pixels at $20\times$ magnification, corresponding to $128\,\mu\text{m}$).
* The resulting field $I(\mathbf{x}) \in [0, 1]$ is rendered through the `jet` or `plasma` colormap and alpha-blended ($\alpha = 0.55$) onto the downsampled diagnostic whole slide image.

---

### 2. Histological Ground-Truthing & Patient-Level Independence

To test whether high-attention tiles selectively capture the stromal microenvironment while strictly avoiding pseudoreplication:
* **Within-Slide Attention Ranking**: Raw attention weights $a_i$ sum to 1 over bag size $N_s$ and cannot be compared directly across slides of varying tile counts. We rank attention weights within each slide:

  $$
  \tilde{a}_i = \frac{\text{rank}(a_i) - 1}{N_s - 1} \in [0, 1]
  $$

* **High-Attention Hotspots**: Tiles with maximal within-slide attention rank.
* **Low-Attention Baselines**: Tiles with minimal within-slide attention rank.

#### A. Stromal Cell Reporting vs. Unsubstantiated CAF Claims:
HoVer-Net PanNuke class 2 corresponds to generic Connective / Stromal tissue (fibroblasts, pericytes, smooth muscle cells, vascular stroma). In the absence of single-cell antibody validation (e.g., $\alpha$-SMA / FAP multiplex co-staining), these cells are reported strictly as **Stromal Cells**, and their spatial concentration is termed **Stromal Cell Enrichment**.

#### B. Statistical Independence & Patient-Level Summaries:
Thousands of patches from one slide are not independent patients. To eliminate tile-level pseudoreplication:
1. We compute patient-level mean cellular fractions in high-attention tiles ($\bar{f}_{p, \mathcal{H}}$) and low-attention tiles ($\bar{f}_{p, \mathcal{L}}$).
2. We evaluate statistical significance across $N = 107$ independent paired patients using a **two-sided Paired Wilcoxon Signed-Rank Test**:

   $$
   W = \sum_{p=1}^N \text{sgn}(\bar{f}_{p, \mathcal{H}} - \bar{f}_{p, \mathcal{L}}) \cdot \text{Rank}(|\bar{f}_{p, \mathcal{H}} - \bar{f}_{p, \mathcal{L}}|)
   $$

3. We fit a **Hierarchical Linear Mixed-Effects Model (`MixedLM`)** directly modeling patches nested within patients:

   $$
   f_{i, p, \text{Stroma}} = \beta_0 + \beta_1 \cdot \mathbb{I}(\text{is\_high\_attention}_{i, p}) + u_p + \epsilon_{i, p}, \quad u_p \sim \mathcal{N}(0, \sigma_u^2)
   $$

   Where $\beta_1$ quantifies the fixed effect of attention tier on stromal fraction, and $u_p$ accounts for patient-level random intercepts.
4. Fold Enrichment Ratio (FER) and paired Cohen's $d_z$:

   $$
   \text{FER}_{\text{Stroma}} = \frac{\frac{1}{N}\sum_{p} \bar{f}_{p, \mathcal{H}, \text{Stroma}}}{\frac{1}{N}\sum_{p} \bar{f}_{p, \mathcal{L}, \text{Stroma}}}, \quad d_z = \frac{\bar{\Delta}_{\text{Stroma}}}{s_{\Delta}}
   $$

---

### 3. Data-Driven Spatial Cellular Niche Discovery

To identify higher-order cellular microenvironments without forcing heuristic preset rules:
1. **Physical Micrometre Coordinate Transform**:
   Using validated slide resolution $\text{MPP}_X$, convert all cell centroids into physical coordinates:

   $$
   x_{\mu\text{m}} = x_{\text{level0}} \times \text{MPP}_X, \quad y_{\mu\text{m}} = y_{\text{level0}} \times \text{MPP}_X
   $$

2. **Local Microenvironment Graph Spheres**:
   For each cell $c$, construct a spatial $k$-nearest neighbor sphere ($k=30$ neighbors) using a $k$-d tree in micrometres.
   Compute composition vector $\mathbf{v}_c \in [0, 1]^5$:

   $$
   \mathbf{v}_c = \left[ p_{\text{Tumor}}, p_{\text{TIL}}, p_{\text{Stroma}}, p_{\text{Dead}}, p_{\text{Epi}} \right]
   $$

3. **Standardization & Empirical Clustering**:
   Standardize composition vectors across all $94,379$ cellular microenvironments ($\mathbf{z}_c = \frac{\mathbf{v}_c - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$).
   Fit unsupervised Mini-Batch $k$-Means ($K=4$, random seed 42) to discover recurrent niches from the data.
4. **Data-Driven Characterization**:
   Instead of forcing preset arbitrary thresholds, characterize each discovered niche strictly from its **observed empirical centroid**:
   * *Niche Cluster 1: Tumor-Predominant Parenchymal Core* (80.1% tumor, 5.3% TIL, 4.0% stroma, radius 31.7 $\mu\text{m}$)
   * *Niche Cluster 2: Stroma-Predominant Fibrovascular Compartment* (48.4% stroma, 18.8% TIL, 18.1% tumor, radius 42.6 $\mu\text{m}$)
   * *Niche Cluster 0: Necrotic / Dead-Predominant Core* (44.8% dead, 29.3% TIL, 19.3% tumor, radius 28.3 $\mu\text{m}$)
   * *Niche Cluster 3: Tumor-Epithelial Mixed Interface* (47.6% tumor, 23.6% epithelial, 12.1% stroma, radius 34.0 $\mu\text{m}$)
5. Quantify patient-level niche enrichment in high-attention hotspots using paired Wilcoxon signed-rank tests.

---

### 4. Molecular Biological Cross-Validation (Gene Signatures & Benjamini-Hochberg FDR)

To cross-validate histology findings against validated transcriptomic phenotypes:

#### A. ESTIMATE Algorithm (Yoshihara et al.):
Using TCGA-BRCA bulk RNA-Seq:
* **Stromal Score**: Quantifies the presence of stromal cells based on an enrichment score across 141 stromal genes.
* **Immune Score**: Quantifies the presence of infiltrating immune cells based on 141 immune genes.
* **ESTIMATE Score**: Combined score negatively correlated with tumor purity:

  $$
  \text{Tumor Purity} = \cos(0.6049872018 + 0.0001462884 \times \text{ESTIMATE Score})
  $$

#### B. Single-Sample Gene Set Scoring (Mean $z$-Score):
For a gene signature $\mathcal{G} = \{g_1, g_2, \dots, g_G\}$ (e.g., CAF Activation or TGF-$\beta$ signaling):

$$
S_{\mathcal{G}, p} = \frac{1}{G} \sum_{g \in \mathcal{G}} z_{g, p}
$$

Where $z_{g, p} = \frac{y_{g, p} - \mu_g}{\sigma_g}$ is the cross-patient standardized expression of gene $g$.

Key Curated Signatures:
* **Canonical CAF Markers**: `ACTA2`, `FAP`, `COL1A1`, `COL3A1`, `VIM`, `PDGFRB`, `POSTN`.
* **TGF-$\beta$ Signaling**: `TGFB1`, `TGFB2`, `TGFBR1`, `TGFBR2`, `SMAD2`, `SMAD3`, `SERPINE1`.
* **Hallmark EMT**: `CDH2`, `VIM`, `FN1`, `SNAI1`, `SNAI2`, `TWIST1`, `ZEB1`, `ZEB2`.
* **Cytotoxic T-Lymphocyte (CTL)**: `CD8A`, `CD8B`, `GZMA`, `GZMB`, `PRF1`, `IFNG`.
* **T-Cell Dysfunction & Exclusion (TIDE Signature)**: Pro-fibrotic CAF markers paired with cytotoxic suppression metrics.

We evaluate Spearman rank correlation ($\rho$) and Benjamini-Hochberg FDR ($q$) between continuous *sFRP4* mRNA and each molecular signature score.

---

## 4. Deep Learning & Spatial Architecture Flow

```mermaid
flowchart TD
    subgraph INPUTS ["Phase 3 Multimodal Deliverables"]
        ATTN["Patch Attention Tables\noutput/phase3_multimodal/attention_weights/*.parquet\n(x, y, a_i, percentile)"]
        CELLS["Phase 2 HoVer-Net Instance Segmentation\noutput/phase2_features/cell_detections/*.parquet\n(Centroids, Classes, Contours)"]
        RNA["Curated Transcriptomics\noutput/phase1_cohort/tcga_tnbc_cohort_master.csv\n(sFRP4, RNA-Seq Matrix)"]
    end

    subgraph STEP1 ["1. Spatial Heatmap Reconstruction"]
        ATTN --> COORD_MAP["Project Level-0 Tile Centroids"]
        COORD_MAP --> GAUSS["2D Gaussian Kernel Smoothing (sigma = 128 um)"]
        GAUSS --> OVERLAY["Jet/Plasma Colormap Alpha-Blending onto WSI"]
        OVERLAY --> HEATMAP_PNG["WSI Heatmap Images\noutput/phase4_niche_evaluation/heatmaps/*.png"]
    end

    subgraph STEP2 ["2. Histological Ground-Truthing"]
        ATTN & CELLS --> TIER_SPLIT["Partition Patches: High (a_i >= 0.90) vs Low (a_i <= 0.10)"]
        TIER_SPLIT --> CELL_COUNT["Compute PanNuke Cellular Fractions\n(Tumor, Stroma, TIL, Dead, Epi)"]
        CELL_COUNT --> STAT_TEST["Mann-Whitney U Test & Cohen's d\nFold Enrichment Ratio (FER)"]
        STAT_TEST --> ENRICH_CSV["output/phase4_niche_evaluation/\nniche_enrichment_analysis.csv"]
    end

    subgraph STEP3 ["3. Spatial Cellular Niche Discovery"]
        CELLS --> KNN_GRAPH["k-NN Graph Spheres (k=30 neighbors)"]
        KNN_GRAPH --> NICHE_CLUST["k-Means Clustering into 4 Recurrent Niches\n(CAF Barrier, Trapped TILs, Tumor Core, Margin)"]
        NICHE_CLUST --> CO_LOC["Co-Localization Index with High Attention"]
        CO_LOC --> NICHE_CSV["output/phase4_niche_evaluation/\nspatial_niche_profiles.csv"]
    end

    subgraph STEP4 ["4. Molecular & Pathway Cross-Validation"]
        RNA --> SIGNATURES["Compute Signature Scores\n(ESTIMATE, CAFs, TGF-beta, Hallmark EMT, CTLs)"]
        SIGNATURES --> CORR_ANALYSIS["Spearman Rank Correlation & FDR Adjustment\nsFRP4 vs Biological Pathway Scores"]
        CORR_ANALYSIS --> SIG_CSV["output/phase4_niche_evaluation/\ngene_signature_correlations.csv"]
    end

    subgraph SUMMARY ["Phase 4 Master Deliverable"]
        HEATMAP_PNG & ENRICH_CSV & NICHE_CSV & SIG_CSV --> MASTER_JSON["output/phase4_niche_evaluation/\nphase4_execution_summary.json"]
    end
```

---

## 5. Technical Implementation Details & Script Pipeline

### Step-by-Step Script Pipeline:
* **Script**: `src/phase4_spatial_evaluator.py`
* **Inputs**:
  * `output/phase3_multimodal/multimodal_cohort_integrated.csv`
  * `output/phase3_multimodal/attention_weights/*.parquet` (109 slide attention tables)
  * `output/phase2_features/cell_detections/*.parquet` (HoVer-Net cellular coordinates)
  * `output/phase2_features/slide_spatial_metrics.csv`
  * `data/data_mrna_seq_v2_rsem.csv` (Bulk RNA-Seq matrix for ESTIMATE/pathways)
* **Execution Flow**:
  1. Load patch attention weights and construct 2D spatial coordinates for each slide.
  2. Compute 2D Gaussian smoothed attention heatmaps and save visualization maps.
  3. Overlay HoVer-Net nuclear instance classifications onto high- vs. low-attention patches; calculate Mann-Whitney $U$, fold enrichment ratios, and Cohen's $d$.
  4. Run $k$-NN spatial niche clustering ($k=30, K=4$) to quantify microenvironment architectures.
  5. Extract RNA-Seq gene signatures (ESTIMATE, canonical CAF markers, TGF-$\beta$, EMT, cytotoxic T-cells) and calculate Spearman rank correlations with FDR adjustments.
  6. Emit all analytical CSV tables and master execution summary to `output/phase4_niche_evaluation/`.

### Directory & Output File Schema:
```text
output/phase4_niche_evaluation/
├── heatmaps/                               # Spatial attention heatmap images
│   ├── TCGA-A2-A4S1-01Z-00-DX1_heatmap.png
│   ├── TCGA-AC-A6IW-01Z-00-DX1_heatmap.png
│   └── ...
├── niche_enrichment_analysis.csv           # Cellular composition of High vs Low attention tiles
├── spatial_niche_profiles.csv              # k-NN cellular neighborhood niche distributions
├── gene_signature_correlations.csv         # ESTIMATE, CAF, TGF-beta, & EMT pathway correlations
└── phase4_execution_summary.json           # Comprehensive audit log of spatial validation
```

---

## 6. Phase 4 Defense Q&A: What Your Committee Will Ask

### Q1: "How do you prove that your Attention-MIL model is truly identifying *sFRP4* biology rather than just attending to tissue density or slide edges?"
> **Your Answer**: *"In Phase 4, we evaluate high-attention patches against independent HoVer-Net nuclear instance classifications aggregated at the patient level across $N=107$ paired patient slides to avoid pseudoreplication. We quantify cellular composition in tiles within the top 10% of attention weights versus the bottom 10%. Rather than uniform cellularity, we observed a statistically significant, selective enrichment of stromal/connective tissue cells (mean 23.0% in high attention vs. 14.1% in low attention; fold enrichment ratio = 1.631x, paired Wilcoxon $p = 0.00486$; Hierarchical Linear Mixed Model $\beta = +0.0923, p = 0.000908$), while neoplastic tumor cells showed significant depletion (41.0% vs. 55.0%, FER = 0.745x, $p = 0.000602$). It is important to note that HoVer-Net's connective class captures stromal nuclei broadly rather than antibody-confirmed CAFs, and attention maps reflect model salience rather than proving biological causality; nonetheless, this empirical enrichment demonstrates that the attention mechanism prioritizes the stromal compartment associated with sFRP4 expression."*

### Q2: "*sFRP4* is canonically described as a Wnt antagonist. Why do you hypothesize that it correlates with TGF-$\beta$ signaling and fibrotic desmoplasia in TNBC?"
> **Your Answer**: *"While early literature characterized sFRP4 as an epithelial Wnt antagonist acting as a putative tumor suppressor, recent single-cell transcriptomic studies and bulk RNA-Seq co-expression patterns show that in invasive breast cancer, sFRP4 is predominantly expressed in the stromal compartment. In our TCGA analysis, sFRP4 correlates strongly with ESTIMATE Stromal Score (Spearman $\rho = 0.744, p < 10^{-19}$), collagen genes (*COL3A1* $\rho = 0.769$, *COL1A1* $\rho = 0.762$), canonical stromal/CAF markers (*ACTA2*, *FAP*; composite signature $\rho = 0.723, p < 10^{-17}$), and TGF-$\beta$ signaling ($\rho = 0.597, p < 10^{-11}$). This supports the hypothesis that in TNBC, elevated sFRP4 reflects a desmoplastic stromal reaction and active TGF-$\beta$ program, which co-occurs with lymphocyte sequestration in the stroma."*

### Q3: "How do you reconcile the physical resolution difference between bulk RNA-Seq (whole tumor homogenate) and patch-level spatial heatmaps ($512 \times 512$ tiles)?"
> **Your Answer**: *"This resolution gap is precisely why our pipeline utilizes Weakly-Supervised Multiple Instance Learning. Bulk RNA-Seq provides only a single scalar value per patient, homogenizing diverse microenvironmental compartments. MIL explicitly models this asymmetry by treating the whole slide image as a bag of instances and using gated attention to learn instance importance weights. Phase 4 provides the critical reverse translation: by projecting the learned attention weights back onto the physical $(x, y)$ coordinates of the Whole Slide Image and overlaying single-cell segmentations, we evaluate the histological environments prioritized by the model."*

### Q4: "Could high stromal content simply mean low tumor purity, confounding your biomarker claims?"
> **Your Answer**: *"Tumor purity merely measures the global fraction of tumor cells versus stroma in bulk tissue. However, two tumors with identical tumor purity can exhibit completely different spatial architectures: one may be an 'immune-inflamed' tumor with lymphocytes thoroughly infiltrating malignant nests, while the other is an 'immune-excluded' tumor where lymphocytes are physically barricaded in fibrous stroma away from cancer cells. Phase 4 demonstrates that sFRP4 is not merely correlated with bulk stromal abundance (ESTIMATE Stromal Score), but specifically with the spatial exclusion architecture: high sFRP4 correlates with elevated stromal-to-intratumoral TIL ratios (sTIL/iTIL) and increased Euclidean lymphocyte exclusion distance, even after controlling for tumor purity in multivariable models."*

### Q5: "What is the clinical translational utility of generating these WSI attention heatmaps?"
> **Your Answer**: *"In clinical pathology, standard H&E stained Whole Slide Images are ubiquitous and cost-effective compared to high-plex spatial transcriptomics. By showing that an Attention-MIL model trained on routine H&E slides preferentially attends to stroma-enriched microenvironments associated with sFRP4 expression, we demonstrate the potential of digital pathology to serve as an exploratory computational tool for characterizing stromal patterns in TNBC. Any therapeutic implications, such as selecting patients for stroma-targeting combination therapies, represent translational hypotheses requiring future prospective validation."*
