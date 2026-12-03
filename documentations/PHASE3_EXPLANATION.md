# Phase 3: Multimodal Integration with *sFRP4* mRNA Expression

---

## 1. Phase Overview & Objectives

Phase 3 serves as the **multimodal integrative nexus** of the entire Triple-Negative Breast Cancer (TNBC) investigation. Here, the computational pathology features extracted from gigapixel diagnostic Whole Slide Images (WSIs) in Phase 2—specifically single-cell spatial topology networks, desmoplastic CAF barrier metrics, immune exclusion distances, and 1024-dimensional pathology foundation representations (ViT-Large / UNI)—are formally integrated with high-dimensional transcriptomic profiling ($\log_2(\text{RSEM} + 1)$ *sFRP4* mRNA expression).

### Core Objectives:
1. **Multimodal Data Alignment & Cohort Harmonization**: Merge patient-level RNA-Seq transcriptomic expression profiles with slide-level quantitative spatial histology metrics and patch-level foundation model embeddings.
2. **Dual-Track Multimodal Integration Architecture**:
   * **Track A (Interpretable Regularized Spatial Regression & Biomarker Correlation)**:
     * Univariate non-parametric Spearman rank correlation ($\rho$) and Pearson linear correlation ($r$) between continuous *sFRP4* mRNA expression and spatial TME metrics (Stromal-to-Tumor Ratio [STR], sTIL/iTIL exclusion index, TIL exclusion distance, peritumoral CAF barrier density, and Delaunay graph barrier indices).
     * Multivariable regularized spatial regression (**Elastic Net / Ridge / Lasso**) with 5-fold cross-validation to assess how much variance in *sFRP4* expression ($R^2$) is explained exclusively by spatial histology architecture.
     * Multivariable confounding adjustments controlling for patient age, AJCC pathologic tumor stage, and tumor purity.
   * **Track B (Weakly-Supervised Attention-Based Multiple Instance Learning — Attention-MIL / CLAM)**:
     * Formulate slide-level prediction of *sFRP4* expression as a Multiple Instance Learning problem, treating each gigapixel slide as a "bag" $\mathcal{B} = \{\mathbf{h}_1, \dots, \mathbf{h}_N\}$ of $N$ patch feature vectors $\mathbf{h}_i \in \mathbb{R}^{1024}$.
     * Implement Gated Attention-MIL (Ilse et al.) to learn slide-level aggregation weights $a_i \in [0, 1]$ reflecting the relative contribution of each histological patch to the patient's *sFRP4* molecular phenotype.
     * Dual operational heads:
       * **Continuous Regression Head**: Direct prediction of continuous $\log_2(\text{RSEM} + 1)$ *sFRP4* expression using Smooth L1 (Huber) loss.
       * **Tertile Classification Head**: High vs. Low *sFRP4* tertile discrimination using cross-entropy with Negative Log-Likelihood and AUC-ROC evaluation.
3. **Cross-Validation & Rigorous Statistical Evaluation**:
   * Stratified 5-Fold Cross-Validation across patient IDs (ensuring strict zero data leakage across folds).
   * Evaluation metrics: Spearman $\rho$, Pearson $r$, Mean Squared Error (MSE), Mean Absolute Error (MAE), $R^2$, and Classification AUC-ROC / PR-AUC.
4. **Harmonized Output Architecture & Artifact Generation**:
   * Master integrated analytical tables (`output/phase3_multimodal/multimodal_cohort_integrated.csv`).
   * Track A spatial correlation & regression matrices (`output/phase3_multimodal/track_a_spatial_regression.csv`).
   * Track B MIL training checkpoints, loss curves, and fold predictions (`output/phase3_multimodal/track_b_attention_mil_summary.json`).
   * Slide patch attention weight tables (`output/phase3_multimodal/attention_weights/*.parquet`) directly fueling Phase 4 spatial attention heatmap rendering.

---

## 2. Biological & Multimodal Pathology Rationale

### A. The Molecular Mystery: Why Does *sFRP4* Need Spatial Validation?
* Bulk RNA-Seq homogenizes millions of cells into an average transcript abundance value. A patient with high *sFRP4* expression could, in theory, simply have high tumor stromal infiltration or a higher proportion of non-malignant fibroblasts.
* However, our central hypothesis posits that *sFRP4* is not merely an inert bystander marker of stroma quantity, but a functional driver of an **immune-excluding myofibroblastic CAF architecture**.
* By bridging bulk transcriptomics with cellular spatial coordinates, Phase 3 tests whether higher *sFRP4* transcription correlates specifically with the **spatial arrangement** of the microenvironment:

  $$
  \text{Hypothesis: } \uparrow sFRP4 \implies \uparrow \text{STR} \land \uparrow \text{Immune Exclusion Index } (\text{sTIL/iTIL}) \land \uparrow \text{TIL Exclusion Distance } (\bar{D}_{\text{excl}}) \land \uparrow \text{CAF Barrier Density}
  $$

### B. Why Dual Tracks: Interpretable Spatial Regression (Track A) vs. Deep Foundation MIL (Track B)?
1. **Track A (Biological Interpretability)**:
   * Uses explicitly engineered cellular metrics: cell counts, physical distances in microns ($\mu\text{m}$), and Delaunay graph edge fractions.
   * Clinical pathologists and tumor biologists demand interpretability: *"If sFRP4 expression rises by 1 unit, does the physical distance separating lymphocytes from neoplastic cells increase proportionally?"*
   * Immune checkpoint inhibitors (anti-PD-1 pembrolizumab) fail when cytotoxic T cells cannot physically contact cancer cells. Track A directly tests this physical barrier hypothesis.
2. **Track B (Unbiased Foundation Feature Discovery)**:
   * Uses 1024-dimensional deep embeddings from pathology foundation models (ViT-Large / UNI).
   * Captures subtle, high-order morphological features beyond nuclear coordinates—such as collagen fiber bundle alignment, extracellular matrix (ECM) density, stromal hyalinization, and nuclear pleomorphism—that are invisible to simple cell centroid counting.
   * Weakly supervised Attention-MIL automatically learns *which* tissue patches drive *sFRP4* expression without requiring manual pixel annotations.

---

## 3. Mathematical Formulations of Multimodal Integration

### 1. Track A: Non-Parametric Rank Correlation & Elastic Net Spatial Regression
Let $\mathbf{y} \in \mathbb{R}^M$ represent continuous *sFRP4* mRNA expression ($\log_2(\text{RSEM} + 1)$) across $M$ patients.
Let $\mathbf{X} \in \mathbb{R}^{M \times P}$ represent the standardized design matrix of $P$ extracted spatial TME metrics (STR, sTIL/iTIL ratio, exclusion distance, CAF barrier density, Delaunay edge fractions, graph barrier index).

#### A. Spearman Rank Correlation:

$$
r_s = 1 - \frac{6 \sum_{k=1}^M d_k^2}{M(M^2 - 1)}
$$

Where $d_k = \text{rank}(y_k) - \text{rank}(x_{k, j})$. Significance is evaluated with a two-tailed Student's $t$-test:

$$
t = r_s \sqrt{\frac{M - 2}{1 - r_s^2}} \sim t_{M-2}
$$

$p$-values are adjusted across all biomarkers using Benjamini-Hochberg False Discovery Rate (FDR).

#### B. Elastic Net Regularized Spatial Regression:

$$
\hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \left\{ \frac{1}{2M} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \left( \alpha \|\boldsymbol{\beta}\|_1 + \frac{1 - \alpha}{2} \|\boldsymbol{\beta}\|_2^2 \right) \right\}
$$

* $\alpha \in [0, 1]$ balances the $\ell_1$ penalty (feature selection / sparsity) and the $\ell_2$ penalty (grouping of collinear spatial metrics, such as STR and CAF barrier density).
* Hyperparameters $\lambda$ and $\alpha$ are tuned via 5-fold cross-validation.
* The out-of-fold coefficient of determination ($R^2$) quantifies the percentage of *sFRP4* expression variance explained exclusively by spatial histology architecture:

  $$
  R^2 = 1 - \frac{\sum_{k=1}^M (y_k - \hat{y}_k)^2}{\sum_{k=1}^M (y_k - \bar{y})^2}
  $$

---

### 2. Track B: Attention-Based Multiple Instance Learning (Attention-MIL)
Each Whole Slide Image is represented as a bag $\mathcal{B}_k = \{\mathbf{h}_1, \mathbf{h}_2, \dots, \mathbf{h}_{N_k}\}$, where each instance $\mathbf{h}_i \in \mathbb{R}^D$ ($D = 1024$) is a foundation ViT feature embedding corresponding to patch $i$.

#### A. Gated Attention Mechanism (Ilse et al., 2018):
To handle complex non-linear patch importance while remaining invariant to permutation and variable bag sizes ($N_k$):

$$
\mathbf{a}_i = \frac{\exp\left( \mathbf{w}^T \left( \tanh(\mathbf{V} \mathbf{h}_i^T) \odot \text{sigmoid}(\mathbf{U} \mathbf{h}_i^T) \right) \right)}{\sum_{j=1}^{N_k} \exp\left( \mathbf{w}^T \left( \tanh(\mathbf{V} \mathbf{h}_j^T) \odot \text{sigmoid}(\mathbf{U} \mathbf{h}_j^T) \right) \right)}
$$

Where:
* $\mathbf{V} \in \mathbb{R}^{L \times D}$ and $\mathbf{U} \in \mathbb{R}^{L \times D}$ are learnable projection matrices ($L = 256$, $D = 1024$).
* $\mathbf{w} \in \mathbb{R}^{L \times 1}$ is a learnable attention projection vector.
* $\odot$ denotes the element-wise Hadamard product. The $\tanh(\cdot)$ non-linearity introduces expressive modeling, while $\text{sigmoid}(\cdot)$ acts as an information gate.
* $\sum_{i=1}^{N_k} a_i = 1$ ensures attention weights form a valid probability distribution over patches.

#### B. Slide Representation & Dual Prediction Heads:
The aggregated slide representation vector $\mathbf{h}_{\text{slide}} \in \mathbb{R}^D$ is computed as the attention-weighted sum:

$$
\mathbf{h}_{\text{slide}} = \sum_{i=1}^{N_k} a_i \mathbf{h}_i
$$

1. **Continuous Regression Head**:

   $$
   \hat{y}_{\text{slide}} = \mathbf{w}_{\text{reg}}^T \mathbf{h}_{\text{slide}} + b_{\text{reg}}
   $$

   Optimized with **Smooth L1 Loss** (Huber Loss, $\delta = 1.0$) for outlier robustness:

   $$
   \mathcal{L}_{\text{reg}}(y, \hat{y}) = \begin{cases} 0.5 (y - \hat{y})^2 & \text{if } |y - \hat{y}| < 1 \\ |y - \hat{y}| - 0.5 & \text{otherwise} \end{cases}
   $$

2. **Tertile Classification Head (High vs. Low *sFRP4*)**:

   $$
   \hat{\mathbf{p}} = \text{softmax}\left( \mathbf{W}_{\text{cls}} \mathbf{h}_{\text{slide}} + \mathbf{b}_{\text{cls}} \right)
   $$

   Optimized with **Negative Log-Likelihood / Cross-Entropy Loss**:

   $$
   \mathcal{L}_{\text{cls}}(y, \hat{\mathbf{p}}) = - \sum_{c \in \{0, 1\}} \mathbb{I}(y = c) \log \hat{p}_c
   $$

---

## 4. Deep Learning & Multimodal Integration Architecture

```mermaid
flowchart TD
    subgraph INPUTS ["Multimodal Data Inputs"]
        RNA["Phase 1 RNA-Seq Data\nContinuous sFRP4 mRNA (log2 RSEM+1)\nTertile Labels (High, Mid, Low)"]
        SPATIAL["Phase 2 Spatial Pathology Metrics\nslide_spatial_metrics.csv\nSTR, sTIL/iTIL, Exclusion Dist, CAF Barrier"]
        EMBED["Phase 2 Foundation Embeddings\npatch_embeddings/*.h5\n1024-D ViT-Large Tensors per Patch"]
    end

    subgraph TRACK_A ["Track A: Interpretable Regularized Spatial Regression"]
        SPATIAL --> CORR["Spearman & Pearson Rank Correlations\nUnivariate sFRP4 vs TME Biomarkers"]
        SPATIAL --> ENET["Elastic Net / Ridge Multivariable Regression\n5-Fold Cross-Validation\nHyperparameter Grid Search (alpha, lambda)"]
        RNA --> CORR
        RNA --> ENET
        ENET --> RES_A["Track A Results\nFeature Importance & Coeffs\nR2 Variance Explained\nConfounder-Adjusted p-values"]
    end

    subgraph TRACK_B ["Track B: Weakly-Supervised Attention-MIL (CLAM)"]
        EMBED --> BAGS["Slide Bag Formulation\nN Patches x 1024-D Embeddings"]
        BAGS --> GATED["Gated Attention Network\nU, V Projections + Gating"]
        GATED --> ATTN["Normalized Patch Attention Weights a_i\nSum(a_i) = 1"]
        ATTN --> POOL["Attention-Weighted Pooling\nh_slide = Sum(a_i * h_i)"]
        POOL --> HEAD_REG["Regression Head\nContinuous sFRP4 Prediction"]
        POOL --> HEAD_CLS["Classification Head\nTertile Discrimination (High vs Low)"]
        RNA --> HEAD_REG
        RNA --> HEAD_CLS
        HEAD_REG & HEAD_CLS --> RES_B["Track B Results\nTest Fold R2 / MSE\nClassification AUC-ROC\nAttention Weight Tensors"]
    end

    subgraph OUTPUTS ["Harmonized Phase 3 Outputs"]
        RES_A --> MASTER_P3["output/phase3_multimodal/\nmultimodal_cohort_integrated.csv"]
        RES_B --> MASTER_P3
        ATTN --> HEATMAP_IN["attention_weights/*.parquet\n(Direct Input for Phase 4 WSI Heatmap Rendering)"]
        RES_A --> SUMMARY_P3["phase3_execution_summary.json"]
        RES_B --> SUMMARY_P3
    end
```

---

## 5. Technical Implementation Details & Execution Plan

### Step-by-Step Script Pipeline:
* **Script**: `src/phase3_multimodal_integrator.py`
* **Input**:
  * `output/phase1_cohort/tcga_tnbc_cohort_master.csv` (109 patients with matched WSIs)
  * `output/phase2_features/slide_spatial_metrics.csv` (Phase 2 quantitative spatial metrics)
  * `output/phase2_features/patch_embeddings/*.h5` (1024-D ViT-Large patch embeddings)
* **Execution Flow**:
  1. Merge transcriptomic and spatial pathology tables on `PATIENT_ID` and `SLIDE_ID`.
  2. Run Track A: Calculate univariate Spearman rank correlations, fit 5-fold cross-validated Elastic Net regression, and extract feature importance weights ($\beta$).
  3. Run Track B: Instantiate PyTorch Gated Attention-MIL model, execute 5-fold patient-stratified cross-validation for continuous regression and tertile classification, and extract patch attention weights $a_i$.
  4. Save all models, predictions, feature matrices, and patch attention parquet files to `output/phase3_multimodal/`.

### Directory & Output File Schema:
```text
output/phase3_multimodal/
├── multimodal_cohort_integrated.csv     # Master joined dataset (RNA + Spatial + Foundation metrics)
├── track_a_spatial_regression.csv       # Track A regression coefficients, p-values, R2, and correlations
├── track_b_attention_mil_summary.json   # Track B MIL performance metrics (R2, MSE, AUC-ROC, fold metrics)
├── track_b_model_checkpoints/           # Trained PyTorch state dicts per cross-validation fold
│   ├── mil_reg_fold_0.pt
│   ├── mil_cls_fold_0.pt
│   └── ...
├── attention_weights/                   # Per-slide patch attention coordinates for Phase 4 heatmaps
│   ├── TCGA-A2-A4S1-01Z-00-DX1.parquet
│   ├── TCGA-AC-A6IW-01Z-00-DX1.parquet
│   └── ...
└── phase3_execution_summary.json        # Comprehensive audit log of models, metrics, and runtime
```

---

## 6. Phase 3 Defense Q&A: What Your Committee Will Ask

### Q1: "Why did you use Multiple Instance Learning (MIL) instead of training a standard supervised CNN/ViT on individual tiles?"
> **Your Answer**: *"In computational oncology, bulk RNA-Seq transcriptomics is measured at the whole-patient tissue level, not at the individual patch level. We have only a single global label per slide ($\log_2 \text{sFRP4}$ expression), with no tile-level ground truth. If we assigned the slide-level label to every tile, we would commit a fundamental false-labeling error, because a slide contains a heterogeneous mixture of normal tissue, tumor parenchyma, fat, and stroma—and only specific stromal regions express sFRP4. Multiple Instance Learning (Attention-MIL) is mathematically formulated for this exact weakly-supervised challenge: it treats the slide as a bag of instances and learns an attention mechanism that selectively weights the informative patches while suppressing irrelevant tiles."*

### Q2: "Why formulate both continuous regression and tertile classification for *sFRP4* instead of just a binary median split?"
> **Your Answer**: *"A naive 50/50 median split is notoriously flawed in translational bioinformatics: it introduces artificial dichotomization where two patients with nearly identical expression at the 49th and 51st percentiles are assigned opposite labels, injecting massive label noise into classifier training. In our pipeline, we first treat sFRP4 as a continuous quantitative variable using regularized Elastic Net regression and Spearman rank correlation, capturing the true biological gradient. Second, for categorical validation, we employ a tertile split (top 33% High vs. bottom 33% Low), deliberately dropping the ambiguous middle tertile to maximize signal-to-noise ratio during contrastive learning."*

### Q3: "What does the Gated Attention mechanism in Track B accomplish that simple mean-pooling cannot?"
> **Your Answer**: *"Mean-pooling assigns equal weight ($1/N$) to every patch in the slide, diluting the localized molecular signal with massive glass, necrotic, or non-reactive tissue regions. Max-pooling selects only a single extreme patch, ignoring the collective extent of the microenvironment. The Gated Attention mechanism (Ilse et al.) learns a dynamic, continuous weighting distribution over all patches using a $\tanh$ non-linearity combined with a sigmoidal gating unit: $\mathbf{a}_i \propto \exp(\mathbf{w}^T(\tanh(\mathbf{V}\mathbf{h}_i) \odot \text{sigm}(\mathbf{U}\mathbf{h}_i)))$. This allows the network to model complex non-linear patch interactions, automatically highlight regions with high desmoplastic CAF activity, and directly provide the attention weights required for spatial heatmap reconstruction in Phase 4."*

### Q4: "How do you ensure zero data leakage across your cross-validation folds in Track B?"
> **Your Answer**: *"Data leakage is a rampant failure mode in computational pathology when multiple patches from the same patient are split across training and test sets. In Phase 3, our cross-validation partitioning is strictly performed at the patient level (`GroupKFold` / patient-stratified split), ensuring that all patches and slides belonging to a given patient exist solely in the training fold or solely in the test fold. Furthermore, all feature scalers and normalization statistics are computed strictly on the training partition and applied out-of-sample to the validation fold."*

### Q5: "If Track A already correlates spatial metrics with *sFRP4*, why is Track B foundation model integration necessary?"
> **Your Answer**: *"Track A relies on human-engineered cellular features (HoVer-Net nuclear counts, centroids, and distance thresholds). While highly interpretable, it is constrained by predefined heuristics and cannot capture higher-order histological patterns such as collagen fiber bundle alignment, extracellular matrix density, stromal hyalinization, or complex nuclear pleomorphism. Track B leverages 1024-dimensional representations from pathology foundation models (ViT-Large / UNI), which were pretrained on hundreds of millions of histology patches. Track B captures complementary architectural phenotypes that human-crafted features miss, while Phase 4 will verify whether the foundation model's attention converges on the exact biological CAF niches identified in Track A."*
