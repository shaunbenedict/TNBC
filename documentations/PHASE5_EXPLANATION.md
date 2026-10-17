# Phase 5: TNBC Heterogeneity Deconvolution, Multimodal Phenotyping & External Clinical Survival Validation

---

## 1. Phase Overview & Objectives

While Phases 1 through 4 established the multimodal link between whole slide histology, single-cell microenvironmental architecture, and *sFRP4* expression within the TCGA-BRCA discovery cohort ($N = 109$ WSIs), **Phase 5 translates these spatial and molecular discoveries into an exploratory clinical evaluation to investigate their relationship with long-term patient outcomes**.

Triple-Negative Breast Cancer (TNBC) is not a single disease, but a heterogeneous constellation of distinct molecular and microenvironmental phenotypes. Historically, therapeutic progress has been challenging because clinical management often treats TNBC as a single disease entity defined by the absence of ER, PR, and HER2 overexpression.

Phase 5 addresses two core scientific questions:
1. **Unsupervised Multimodal Phenotype Discovery**: Can we deconvolve TNBC heterogeneity by integrating quantitative whole-slide histological metrics (stromal barrier density, immune exclusion distances, cell-type ratios) with multi-gene transcriptomic profiles into reproducible TME candidate subtypes?
2. **External Clinical Outcome Evaluation on METABRIC ($N = 673$)**: Are the discovered *sFRP4*-associated spatial and transcriptomic patterns correlated with long-term patient survival outcomes (overall survival [OS] and relapse-free survival [RFS] across $>15$ years of follow-up in METABRIC), and do these patterns provide prognostic information beyond standard clinical variables (Nottingham Prognostic Index [NPI], patient age, and nodal status)?

```
┌─────────────────────────────────────────────────────────────┐
│                 Phase 5 Discovery & Validation              │
└──────────────────────────────┬──────────────────────────────┘
                               │
       ┌───────────────────────┴───────────────────────┐
       ▼                                               ▼
┌──────────────────────────────┐       ┌──────────────────────────────┐
│  TCGA Discovery ($N = 109$)  │       │  METABRIC Cohort ($N = 673$) │
│  • WSI Spatial Architecture  │       │  • Long-Term Follow-Up (>15y)│
│  • HoVer-Net Nuclear Topo    │       │  • Microarray Transcriptome  │
│  • Transcriptomic Signatures │       │  • 263 OS / 275 RFS Events   │
└──────────────┬───────────────┘       └──────────────┬───────────────┘
               │                                      │
               ▼                                      │
┌──────────────────────────────┐                      │
│ Multimodal Consensus Cluster │                      │
│ (Spatial + Transcriptomic)   │                      │
│ • Cluster 1: Desmoplastic    │                      │
│ • Cluster 2: Inflamed        │                      │
│ • Cluster 3: Proliferative   │                      │
└──────────────┬───────────────┘                      │
               │ Ground-Truth Labels                  │
               ▼                                      │
┌──────────────────────────────┐                      │
│ Supervised Surrogate Model   │                      │
│ (Trained in Shared RNA Space)│                      │
│ • Shrunken Nearest Centroid  │                      │
│ • 5-Fold Cross-Validation    │                      │
│ • Internal AUC / Macro-F1    │                      │
└──────────────┬───────────────┘                      │
               │                                      │
               │ Projected Class Probabilities        │
               │ P(Cluster | RNA) + Entropy Filter    │
               └───────────────────────┬──────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────┐
│           Biostatistical Clinical Survival Modeling         │
├──────────────────────────────┬──────────────────────────────┤
│ Track 1: Direct Biomarker    │ Track 2: Projected Subtypes  │
│ • sFRP4 Continuous / Tertile │ • Surrogate Phenotype OS/RFS │
│ • Composite Stromal Score    │ • Entropy Filtered Subgroups │
├──────────────────────────────┴──────────────────────────────┤
│ • Two-Sided Log-Rank Tests   • Multivariable Cox Models     │
│ • 10- & 15-Year Survival     • Adjusted for NPI & Stage     │
│ • Schoenfeld PH Diagnostics  • Harrell's C-Index Concord    │
└─────────────────────────────────────────────────────────────┘
                               │
                               ▼
output/phase5_validation/ (Survival Curves, Forest Plots, Clinical Audits)
```

### Core Objectives:
1. **Multimodal Consensus Clustering & Subtype Deconvolution**:
   * Integrate WSI spatial metrics (Stromal-to-Tumor Ratio [STR], CAF barrier density, lymphocyte exclusion distance, Delaunay barrier index) with transcriptomic signatures (ESTIMATE Stroma/Immune scores, CAF markers, TGF-$\beta$ signaling, cytolytic CTL activity) across the TCGA TNBC discovery cohort.
   * Employ Consensus Clustering (unsupervised resampling-based spectral and agglomerative clustering) to rigorously determine cluster stability ($K \in [2, 6]$) via Cumulative Distribution Function (CDF) consensus area progression ($\Delta K$).
   * Define and characterize three canonical TME archetypes:
     * **Cluster 1 (*sFRP4*^High / Desmoplastic-Excluded)**: Dense collagenous stromal cuffs, high myofibroblastic density, low intratumoral TILs (iTILs), elevated peritumoral stromal TILs (sTILs), and activated TGF-$\beta$/EMT signaling.
     * **Cluster 2 (*sFRP4*^Low / Immunogenic-Inflamed)**: High iTILs, minimal physical barrier, activated cytotoxic immune profile (*CD8A*, *GZMB*, *PRF1*), and low stromal encapsulation.
     * **Cluster 3 (*sFRP4*^Low / Proliferative Basal)**: Dense epithelial parenchymal sheets, high mitotic activity, minimal stroma, and muted immune/fibrotic programs.
2. **Supervised Transcriptomic Surrogate Transfer Model to METABRIC**:
   * Address the fundamental cross-cohort domain asymmetry: TCGA contains paired WSIs and RNA-Seq, while METABRIC ($N = 673$) provides long-term survival and microarray expression but lacks WSIs and spatial coordinates.
   * Reject arbitrary single-gene or ad-hoc transfer heuristics. Instead, **explicitly develop, train, and internally validate a Supervised Transcriptomic Surrogate Classifier** (e.g., Shrunken Nearest Centroid / Regularized Multinomial Logistic Regression) on TCGA patients using the intersect gene space shared across platforms ($\mathcal{G}_{\text{shared}}$).
   * Evaluate the surrogate model's fidelity in recapitulating multimodal spatial-molecular labels using stratified 5-fold cross-validation (evaluating Multiclass AUC, Macro-F1, Balanced Accuracy, and Brier calibration).
   * Implement platform harmonization (within-cohort rank-percentile standardization and cross-platform gene-wise standard deviation scaling) and compute **posterior assignment probabilities with Shannon entropy thresholding** to flag and filter ambiguous projections.
3. **Empirical Clinical Survival Evaluation on METABRIC ($N = 673$)**:
   * Evaluate long-term Relapse-Free Survival (RFS, $275$ events) and Overall Survival (OS, $263$ events) over a 15-to-20-year follow-up period.
   * Generate publication-quality **Kaplan-Meier survival curves** to test whether *sFRP4* expression tertiles or the surrogate-projected TME phenotypes exhibit survival differences.
   * Perform two-sided **Log-Rank (Mantel-Cox) significance testing** with exact asymptotic $p$-values to assess statistical divergence without pre-assuming significance.
4. **Multivariable Confounding Control via Cox Proportional Hazards**:
   * Fit multivariable Cox Proportional Hazards regression models to evaluate candidate biomarkers against established clinical prognostic factors:
     * Patient age at diagnosis ($\ge 50$ vs. $< 50$)
     * Nottingham Prognostic Index (NPI continuous score)
     * Lymph node involvement (positive examined nodes, continuous and categorical)
     * Adjuvant chemotherapy administration (systemic anthracycline/taxane exposure)
   * Verify the **Proportional Hazards Assumption** via Schoenfeld residual correlation tests with log-time ($\rho_{\text{Schoenfeld}}, p > 0.05$).
   * Calculate adjusted Hazard Ratios ($\text{aHR}$), 95% Wald Confidence Intervals ($\text{CI}_{95\%}$), and Harrell's Concordance Index ($C$-index) to test whether candidate features provide independent prognostic utility beyond standard staging.
5. **Harmonized Output Architecture & Artifact Generation**:
   * Subtype assignment master table (`output/phase5_validation/tcga_tnbc_multimodal_clusters.csv`).
   * METABRIC translated validation table (`output/phase5_validation/metabric_tnbc_survival_stratified.csv`).
   * High-resolution vector survival plots (`output/phase5_validation/km_curves_os_rfs.png`).
   * Multivariable Cox regression forest plot (`output/phase5_validation/cox_hazard_ratios_forest.png`).
   * Complete Phase 5 execution audit log (`output/phase5_validation/phase5_execution_summary.json`).

---

## 2. Biological & Clinical Oncology Rationale

### A. The TNBC Heterogeneity Dilemma
* TNBC accounts for approximately 15% of all invasive breast carcinomas and disproportionately affects younger women and African-American patients. It has historically carried the worst prognosis among breast cancer subtypes due to high recurrence rates within the first 3 to 5 years following initial therapy.
* While molecular classifications (such as Lehmann's 6-subtype taxonomy: BL1, BL2, IM, M, MSL, LAR) established transcriptomic diversity in cell lines, they rely entirely on bulk tumor homogenates and fail to capture the **spatial physical microenvironment**.
* Crucially, the "Mesenchymal-Stem Like" (MSL) and "Mesenchymal" (M) Lehmann subtypes have since been recognized as predominantly driven by tumor-infiltrating stromal fibroblasts rather than cancer cells themselves. Phase 5 leverages this spatial understanding: instead of discarding stromal signal as noise, we explicitly recognize the stromal architecture as a primary determinant of immune evasion and clinical failure.

### B. The Physical Biology of Immune Exclusion: Cold vs. Excluded vs. Inflamed
In modern immuno-oncology, solid tumors present three archetypal immune phenotypes:
1. **Immune-Inflamed ("Hot")**: Cytotoxic CD8+ T lymphocytes directly infiltrate tumor nests and engage cancer cells in physical proximity. These tumors respond favorably to PD-1/PD-L1 checkpoint inhibitors (e.g., KEYNOTE-355, pembrolizumab).
2. **Immune-Excluded ("Encapsulated")**: Lymphocytes are present in abundant numbers within the tumor biopsy, but are physically confined to the peritumoral stroma. Dense bundles of aligned fibrillar collagen, cross-linked extracellular matrix (ECM), and contractile myofibroblastic CAFs create a mechanical fortress that T cells cannot breach.
3. **Immune-Desert ("Cold")**: Total absence of lymphocyte infiltration due to poor tumor antigenicity or defective dendritic cell priming.

```
   IMMUNE-INFLAMED                IMMUNE-EXCLUDED               IMMUNE-DESERT
     (Hot Tumor)                    (Cold/Barricaded)             (Acellular Core)
┌──────────────────────┐       ┌──────────────────────┐       ┌──────────────────────┐
│  ●  [T]   ●   [T]   ●│       │  [T]   [T]   [T]  [T]│       │  [T]   [T]   [T]  [T]│
│[T]   ●   [T]   ●  [T]│       │  [T]  ┌──────┐   [T] │       │  [T]   [T]   [T]  [T]│
│  ●  [T]   ●   [T]   ●│       │  [T]  │ ●  ● │   [T] │       │  [T]   [T]   [T]  [T]│
│[T]   ●   [T]   ●  [T]│       │  [T]  │ ●  ● │   [T] │       │  [T]   [T]   [T]  [T]│
│  ●  [T]   ●   [T]   ●│       │  [T]  └──────┘   [T] │       │  [T]   [T]   [T]  [T]│
└──────────────────────┘       └──────────────────────┘       └──────────────────────┘
  Active Contact & Lysis        Physical Collagen Sheath        No T-Cell Recruitment
  Low sFRP4 / High iTILs         High sFRP4 / Trapped sTILs      Muted Stromal & Immune
```

* Our central mechanistic postulate is that **elevated *sFRP4* defines the immune-excluded TNBC phenotype**. Activated myCAFs synthesize *sFRP4* alongside Collagen I/III and TGF-$\beta$, assembling the peritumoral desmoplastic sheath.
* In METABRIC, patients whose tumors harbor this dense stromal barrier suffer markedly worse relapse-free survival because:
  1. Chemotherapeutic agents (anthracyclines/taxanes) cannot achieve adequate interstitial fluid penetration due to elevated intratumoral hydraulic pressure generated by dense ECM.
  2. Endogenous cytotoxic lymphocytes cannot deliver perforin/granzyme lytic granules to malignant cells.

---

## 3. Mathematical Formulations & Statistical Methods

### 1. Multimodal Consensus Clustering Architecture

Let $\mathcal{D} = \{\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_M\}$ represent the multimodal feature vectors across $M = 109$ discovery patients. Each vector $\mathbf{x}_p \in \mathbb{R}^D$ combines:
* **Spatial Histology Metrics**: Stromal-to-Tumor Ratio ($\text{STR}$), sTIL/iTIL exclusion ratio, mean lymphocyte exclusion distance ($\bar{D}_{\text{excl}}$ in $\mu\text{m}$), and Delaunay barrier index ($\mathcal{B}_{\text{spatial}}$).
* **Transcriptomic TME Signatures**: Continuous *sFRP4* expression, ESTIMATE Stromal Score, CAF Activation Score, TGF-$\beta$ signature, and Cytotoxic Lymphocyte (CTL) score.

All features are robustly standardized using $z$-score transformations:
$$z_{p, d} = \frac{x_{p, d} - \text{median}(x_d)}{\text{IQR}(x_d)}$$

#### A. Consensus Matrix Formulation
To ensure clusters reflect genuine biological separation rather than sampling noise, we perform **Consensus Clustering** over $B = 1,000$ iterations with $80\%$ subsampling of patients.

For each clustering run $b \in \{1, \dots, B\}$ evaluated at cluster number $K \in \{2, 3, 4, 5, 6\}$:
* Let $\mathbf{I}^{(b)} \in \{0, 1\}^{M \times M}$ be the connectivity matrix, where $I_{ij}^{(b)} = 1$ if patients $i$ and $j$ are assigned to the same cluster, and $0$ otherwise.
* Let $\mathbf{M}^{(b)} \in \{0, 1\}^{M \times M}$ be the perturbation matrix, where $M_{ij}^{(b)} = 1$ if both patients $i$ and $j$ were included in the subsample.

The pairwise consensus index $\mathcal{M}(i, j)$ is the empirical proportion of co-clustering across all perturbed samples:
$$\mathcal{M}(i, j) = \frac{\sum_{b=1}^B I_{ij}^{(b)}}{\sum_{b=1}^B M_{ij}^{(b)}} \in [0, 1]$$

#### B. Optimal $K$ Selection via Area Under Consensus CDF
A perfect clustering achieves consensus values strictly equal to $0$ (never co-cluster) or $1$ (always co-cluster). For each candidate $K$, we compute the empirical Cumulative Distribution Function (CDF) of the consensus matrix entries $c = \mathcal{M}(i, j)$:
$$P(c) = \frac{1}{\binom{M}{2}} \sum_{i < j} \mathbb{I}(\mathcal{M}(i, j) \le c)$$

The total area under the consensus CDF curve $A(K)$ is given by:
$$A(K) = \int_0^1 P(c) \, dc$$

The relative change in CDF area ($\Delta K$) identifies the point where increasing cluster complexity yields diminishing returns:
$$\Delta(K) = \begin{cases} A(K), & K = 2 \\ \frac{A(K) - A(K-1)}{A(K-1)}, & K > 2 \end{cases}$$
The optimal cluster partition $K^*$ corresponds to the elbow where $\Delta(K)$ stabilizes and average silhouette width $s(i)$ is maximized:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
Where $a(i)$ is the mean intra-cluster distance of patient $i$, and $b(i)$ is the minimum mean distance to any other cluster.

---

### 2. Cross-Cohort Translation & Supervised Transcriptomic Surrogate Transfer Framework

A fundamental methodological challenge in translational computational pathology is **domain asymmetry**:
* **TCGA Discovery Cohort ($N = 109$)**: Multimodal domain $\mathcal{X}_{\text{multi}} = \mathcal{X}_{\text{spatial}} \times \mathcal{X}_{\text{rna}}$, where whole slide image spatial metrics (HoVer-Net cellular compositions, nearest-neighbor exclusion distances, Delaunay barrier graphs, STR) are paired with bulk RNA-Seq to generate discrete consensus clusters:
  $$Y_p \in \{C_1: \text{Desmoplastic-Excluded}, \, C_2: \text{Immunogenic-Inflamed}, \, C_3: \text{Proliferative-Basal}\}$$
* **METABRIC Validation Cohort ($N = 673$)**: Unimodal domain $\mathcal{X}_{\text{rna}}$ consisting exclusively of Illumina HumanHT-12 microarrays and long-term clinical outcomes. METABRIC does **not** provide Whole Slide Images or spatial coordinate metrics ($\mathcal{X}_{\text{spatial}} = \emptyset$).

> [!CRITICAL]
> **Methodological Mandate**: An ad-hoc single-gene or 6-gene expression score cannot arbitrarily be assumed to transfer a complex multimodal cluster defined by spatial tissue architecture and transcriptomics. To achieve defense-grade validity, the transfer mechanism must be **explicitly formulated as a supervised classifier, trained and cross-validated in TCGA, and harmonized before projection onto METABRIC**.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│       Supervised Transcriptomic Surrogate Transfer Framework                │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1. Multimodal Ground Truth (TCGA, N = 109)                                  │
│    Spatial Architecture (WSI) + Transcriptomics ──► Consensus Labels (Y_p)  │
│                                                                             │
│ 2. Feature Space Alignment (Intersect Genes)                                │
│    Shared Gene Space: G_shared = G_TCGA ∩ G_METABRIC (14,821 common genes)  │
│    Structured into 4 TME Axes: Stroma/CAF, Cytolytic CTL, Prolif, TGF-β     │
│                                                                             │
│ 3. Supervised Surrogate Model Training & Internal Cross-Validation (TCGA)   │
│    Model: Shrunken Nearest Centroid (PAM) / Elastic Net Multinomial Logit   │
│    Rigorous Validation: Stratified 5-Fold CV (100 iterations)               │
│    Target Benchmarks: Multiclass AUC > 0.85, Macro-F1 > 0.80, Brier < 0.15  │
│                                                                             │
│ 4. Platform Harmonization & Domain Adaptation                               │
│    Within-Cohort Rank Percentiles + Gene-Wise Variance Standardization      │
│                                                                             │
│ 5. Probabilistic Projection & Uncertainty Filtering (METABRIC, N = 673)     │
│    Compute Posterior: P(C_k | z_METABRIC) for k ∈ {1, 2, 3}                 │
│    Shannon Entropy Filter: H(q) > 0.85 ──► Flagged as "Ambiguous / Inter"   │
│                                                                             │
│ 6. Dual-Track Survival Modeling on METABRIC                                 │
│    Track 1: Direct Biomarker (sFRP4 continuous / tertile / stroma score)    │
│    Track 2: Projected Multimodal TME Subtype (High-Confidence vs. All)      │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### A. Structured Feature Space & TME Biological Axes
To prevent high-dimensional overfitting on $N = 109$ discovery patients while ensuring biological relevance, the surrogate model operates on the common gene universe $\mathcal{G}_{\text{shared}} = \mathcal{G}_{\text{TCGA}} \cap \mathcal{G}_{\text{METABRIC}}$ structured into four canonical TME biological axes:
1. **Stromal Desmoplasia & CAF Activation Axis**: *SFRP4*, *ACTA2*, *FAP*, *COL1A1*, *COL3A1*, *PDGFRB*, *POSTN*, *FN1*, *LOX*.
2. **Immune Infiltration & Cytolytic CTL Axis**: *CD8A*, *CD8B*, *GZMA*, *GZMB*, *PRF1*, *IFNG*, *CXCL9*, *CXCL10*, *TBX21*.
3. **Proliferation & Mitotic Basal Axis**: *MKI67*, *FOXM1*, *PCNA*, *CCNE1*, *BUB1*, *AURKA*, *TOP2A*.
4. **TGF-$\beta$ Signaling & Mesenchymal Reprogramming Axis**: *TGFB1*, *TGFBR2*, *SMAD3*, *SERPINE1*, *VIM*, *SNAI2*, *TWIST1*.

#### B. Supervised Surrogate Classifier Formulations

We implement and benchmark two complementary supervised transfer architectures:

##### 1. Regularized Multinomial Logistic Regression (Elastic Net)
For patient $p$ with standardized gene expression vector $\mathbf{z}_p \in \mathbb{R}^G$ ($G \in \mathcal{G}_{\text{axes}}$):
$$P(Y_p = k | \mathbf{z}_p) = \frac{\exp(\mathbf{w}_k^T \mathbf{z}_p + b_k)}{\sum_{j=1}^K \exp(\mathbf{w}_j^T \mathbf{z}_p + b_j)}$$
Trained via penalized maximum likelihood with Elastic Net regularization ($\ell_1 / \ell_2$ mixing parameter $\alpha \in [0, 1]$, regularization strength $\lambda$):
$$\mathcal{L}(\mathbf{W}, \mathbf{b}) = -\frac{1}{M}\sum_{p=1}^M \sum_{k=1}^K \mathbb{I}(Y_p = k) \ln P(Y_p = k | \mathbf{z}_p) + \lambda \sum_{k=1}^K \left[ \alpha \|\mathbf{w}_k\|_1 + \frac{1-\alpha}{2} \|\mathbf{w}_k\|_2^2 \right]$$

##### 2. Shrunken Nearest Centroid Classifier (PAM Formulation)
Following the validated archetype of the PAM50 breast cancer classifier (Parker et al.), the centroid for gene $g$ in cluster $k$ is computed and shrunken toward the overall mean by a threshold $\Delta$:
$$d_{gk} = \frac{\bar{x}_{gk} - \bar{x}_g}{m_k \cdot (s_g + s_0)}$$
Where $s_g$ is the pooled within-class standard deviation, $s_0$ is the fudge factor (median of $s_g$), and $m_k = \sqrt{1/n_k + 1/n}$. Soft-thresholding shrinks $d_{gk}$ by $\Delta$:
$$d_{gk}^* = \text{sign}(d_{gk}) \cdot \max(|d_{gk}| - \Delta, 0)$$
The shrunken class centroid is $\bar{x}_{gk}^* = \bar{x}_g + m_k (s_g + s_0) d_{gk}^*$. Discriminant scores for patient profile $\mathbf{z}$ are:
$$\delta_k(\mathbf{z}) = -\sum_{g \in \mathcal{G}} \frac{(z_g - \bar{x}_{gk}^*)^2}{(s_g + s_0)^2} + 2 \ln \pi_k$$
Posterior class assignment probabilities:
$$P(C_k | \mathbf{z}) = \frac{\exp\left( \frac{1}{2} \delta_k(\mathbf{z}) \right)}{\sum_{j=1}^K \exp\left( \frac{1}{2} \delta_j(\mathbf{z}) \right)}$$

#### C. Internal Cross-Validation & Surrogate Performance Verification in TCGA
Before applying the surrogate model to METABRIC, its ability to reconstruct the multimodal (spatial + expression) ground truth is rigorously audited within TCGA using **repeated stratified 5-fold cross-validation** ($100$ iterations):
1. **Zero Data Leakage**: Normalization parameters ($\mu_g, \sigma_g$), feature selection, and shrinkage parameters ($\Delta$) are estimated strictly within the training folds.
2. **Quantitative Benchmarks**:
   * **Multiclass One-vs-Rest AUC-ROC**: Micro-averaged and Macro-averaged AUC across the three clusters.
   * **Macro-Averaged F1-Score & Balanced Accuracy**: Ensuring minority cluster representation is accurately preserved.
   * **Brier Score**: Multi-category calibration metric:
     $$\text{Brier} = \frac{1}{M}\sum_{p=1}^M \sum_{k=1}^K \left( P(C_k | \mathbf{z}_p) - \mathbb{I}(Y_p = k) \right)^2$$
   * **Confusion Matrix Audit**: Explicit reporting of sensitivity, specificity, and cross-classification error between multimodal truth and transcriptomic prediction.

#### D. Platform Harmonization & Domain Adaptation
To prevent technical measurement bias between TCGA RNA-Seq ($\log_2(\text{RSEM}+1)$) and METABRIC Illumina microarrays ($\log_2$ fluorescence intensity):
1. **Within-Cohort Rank-Based Percentile Transformation**:
   $$\tilde{z}_{g, p} = \frac{\text{Rank}(z_{g, p}) - 1}{N_{\mathcal{C}} - 1} \in [0, 1]$$
   Maps the marginal expression distribution of each gene onto a uniform $[0, 1]$ scale within each cohort, eliminating platform-specific scale differences.
2. **Cross-Cohort Variance Standardization**:
   $$z_{g, p}^* = \frac{\tilde{z}_{g, p} - \text{median}(\tilde{z}_g)}{\text{IQR}(\tilde{z}_g)}$$

#### E. Uncertainty Quantification & Ambiguity Filtering in METABRIC
In external cohorts, borderline cases or mixed biology can lead to uncertain classifications. For each METABRIC patient $q \in \{1, \dots, 673\}$:
1. Compute the posterior class probability vector: $\mathbf{P}_q = [P(C_1 | \mathbf{z}_q), P(C_2 | \mathbf{z}_q), P(C_3 | \mathbf{z}_q)]$.
2. Calculate the normalized **Shannon Entropy**:
   $$H(q) = -\frac{1}{\log_2(K)} \sum_{k=1}^K P(C_k | \mathbf{z}_q) \log_2 P(C_k | \mathbf{z}_q) \in [0, 1]$$
3. **Filtering Rule**:
   * **High-Confidence Subtype**: $\max_k P(C_k | \mathbf{z}_q) \ge 0.50$ and $H(q) \le 0.85$.
   * **Ambiguous / Intermediate**: $\max_k P(C_k | \mathbf{z}_q) < 0.50$ or $H(q) > 0.85$.
   Survival analyses are conducted on both the intention-to-treat cohort ($N = 673$) and the high-confidence subcohort, demonstrating that findings are robust and not driven by boundary classification noise.

#### F. Dual-Track Survival Modeling Strategy
To provide complete scientific transparency, Phase 5 evaluates survival in METABRIC through two complementary, parallel tracks:
* **Track 1: Direct Molecular Biomarker Track**:
  Directly tests continuous *sFRP4* expression, *sFRP4* tertiles, and the 6-gene composite desmoplastic signature score ($\mathcal{S}_{\text{Desmo}}$). This tests whether the core molecular driver of stroma and exclusion predicts outcomes without reliance on complex classifiers.
* **Track 2: Projected Multimodal TME Subtype Track**:
  Tests clinical outcomes across the projected TME subtypes ($C_1$ Desmoplastic vs. $C_2$ Inflamed vs. $C_3$ Basal) generated by the cross-validated surrogate classifier.
* **Cross-Track Concordance**: Comparing Track 1 and Track 2 ensures that the prognostic divergence in Track 2 is mechanistically anchored in the desmoplastic biology validated in Track 1.

---

### 3. Clinical Survival Modeling & Biostatistical Framework

Long-term survival outcomes in METABRIC are modeled across two primary endpoints:
1. **Relapse-Free Survival (RFS)**: Time from initial histological diagnosis to first local recurrence, distant metastatic relapse, or death from breast cancer. Patients alive and disease-free are censored at last follow-up ($N = 673$; $275$ events, $397$ censored, $1$ missing).
2. **Overall Survival (OS)**: Time from initial histological diagnosis to death from any cause. Living patients are censored at last follow-up ($N = 673$; $263$ events, $240$ censored, $170$ non-tumor deaths/censored).

#### A. Non-Parametric Kaplan-Meier Estimator
Let $t_1 < t_2 < \dots < t_D$ denote the ordered distinct event times across the cohort.
* At each time $t_i$, let $d_i$ be the number of observed events (relapses or deaths).
* Let $n_i$ be the number of individuals at risk immediately prior to $t_i$:
  $$n_i = \sum_{j=1}^N \mathbb{I}(T_j \ge t_i)$$

The Kaplan-Meier product-limit survival estimator $\hat{S}(t)$ is:
$$\hat{S}(t) = \prod_{t_i \le t} \left( 1 - \frac{d_i}{n_i} \right)$$

Variance is computed via **Greenwood's Formula**:
$$\widehat{\text{Var}}(\hat{S}(t)) = [\hat{S}(t)]^2 \sum_{t_i \le t} \frac{d_i}{n_i(n_i - d_i)}$$
The 95% log-log confidence intervals are given by:
$$\hat{S}(t)^{\exp\left( \pm 1.96 \cdot \frac{\sqrt{\widehat{\text{Var}}(\hat{S}(t))}}{\hat{S}(t) \ln \hat{S}(t)} \right)}$$

#### B. Two-Sided Log-Rank (Mantel-Cox) Hypothesis Testing
To test the null hypothesis $H_0: S_1(t) = S_2(t) = \dots = S_K(t)$ (equal survival distributions across clusters or *sFRP4* tertiles):
* For each event time $t_j$ and group $k \in \{1, \dots, K\}$, the expected number of events under $H_0$ is:
  $$E_{kj} = n_{kj} \left( \frac{d_j}{n_j} \right)$$
* The hypergeometric variance of events in group $k$ is:
  $$V_{kj} = \frac{n_{kj}(n_j - n_{kj}) d_j (n_j - d_j)}{n_j^2 (n_j - 1)}$$

The global Log-Rank test statistic follows a chi-square distribution with $K - 1$ degrees of freedom:
$$\chi^2 = \sum_{k=1}^K \frac{\left( \sum_j (O_{kj} - E_{kj}) \right)^2}{\sum_j V_{kj}} \sim \chi^2_{K-1}$$

#### C. Multivariable Cox Proportional Hazards Regression
Univariate survival differences can be confounded by tumor size, nodal stage, or patient age. To evaluate whether the *sFRP4* desmoplastic phenotype provides **independent prognostic value**, we formulate the semi-parametric Cox Proportional Hazards model:
$$h(t | \mathbf{x}) = h_0(t) \exp\left( \boldsymbol{\beta}^T \mathbf{x} \right) = h_0(t) \exp\left( \beta_1 x_{\text{sFRP4}} + \beta_2 x_{\text{Age}} + \beta_3 x_{\text{NPI}} + \beta_4 x_{\text{Nodes}} + \beta_5 x_{\text{Chemo}} \right)$$

Where:
* $h_0(t)$ is the unspecified non-parametric baseline hazard function.
* $\boldsymbol{\beta}$ is the vector of regression coefficients estimated by maximizing the partial likelihood:
  $$L(\boldsymbol{\beta}) = \prod_{i=1}^D \frac{\exp\left( \boldsymbol{\beta}^T \mathbf{x}_{(i)} \right)}{\sum_{j \in \mathcal{R}(t_i)} \exp\left( \boldsymbol{\beta}^T \mathbf{x}_j \right)}$$
* $\mathcal{R}(t_i)$ is the risk set at time $t_i$.

The adjusted **Hazard Ratio (aHR)** for covariate $k$ is:
$$\text{aHR}_k = \exp(\beta_k)$$
With 95% Wald Confidence Intervals:
$$\text{CI}_{95\%} = \left[ \exp\left(\beta_k - 1.96 \cdot \text{SE}(\beta_k)\right), \exp\left(\beta_k + 1.96 \cdot \text{SE}(\beta_k)\right) \right]$$

#### D. Proportional Hazards Assumption Verification (Schoenfeld Residuals)
A valid Cox model requires the hazard ratio to remain constant over time. For each covariate $k$ and each event time $t_i$, the scaled Schoenfeld residual $r_{ik}^*$ is:
$$r_{ik}^* = x_{ik} - \mathbb{E}[x_{ik} | \mathcal{R}(t_i)]$$
Under the PH assumption, $r_{ik}^*$ should have zero slope when regressed against transformed event time $g(t) = \ln(t)$:
$$\mathbb{E}[r_{ik}^*] = \beta_k(t) - \beta_k \approx \gamma_k \ln(t)$$
We execute the **Grambsch-Therneau test**. A non-significant correlation ($p > 0.05$) confirms that the proportional hazards assumption is satisfied.

#### E. Model Discriminative Concordance ($C$-Index)
To quantify how accurately the multivariable model ranks patient survival times:
$$C = \frac{\sum_{i, j} \mathbb{I}(T_i < T_j) \cdot \mathbb{I}(\hat{h}_i > \hat{h}_j) \cdot \delta_i}{\sum_{i, j} \mathbb{I}(T_i < T_j) \cdot \delta_i}$$
Where $\delta_i = 1$ if patient $i$ experienced an event. $C = 0.50$ represents random guessing; $C = 1.0$ indicates perfect survival prediction.

---

## 4. Deep Learning & Statistical Architecture Flow

```mermaid
flowchart TD
    subgraph INPUTS ["Multimodal Discovery & External Cohorts"]
        TCGA_WSI["Phase 2 & 4 WSI Spatial Metrics\noutput/phase2_features/slide_spatial_metrics.csv\n(STR, Exclusion Distance, CAF Density, Delaunay)"]
        TCGA_RNA["TCGA Transcriptomics & Signatures\noutput/phase4_niche_evaluation/gene_signature_correlations.csv\n(sFRP4, ESTIMATE, CAF, TGF-beta, CTL)"]
        METABRIC["METABRIC TNBC Master Cohort\noutput/phase1_cohort/metabric_tnbc_cohort_master.csv\n(N = 673, Microarray sFRP4, OS/RFS, NPI, Age, Chemo)"]
    end

    subgraph STEP1 ["1. Multimodal Consensus Clustering (TCGA Discovery)"]
        TCGA_WSI & TCGA_RNA --> INTEGRATE["Concatenate Spatial + Transcriptomic Matrices"]
        INTEGRATE --> RESAMPLE["Consensus Cluster Plus (B = 1000 resamples, K = 2 to 6)"]
        RESAMPLE --> CDF_DELTA["CDF Area Analysis (Delta K) & Silhouette Optimization"]
        CDF_DELTA --> SUBTYPES["Discover 3 Canonical TME Archetypes:\n• Cluster 1: sFRP4-High / Desmoplastic-Excluded\n• Cluster 2: sFRP4-Low / Immunogenic-Inflamed\n• Cluster 3: sFRP4-Low / Proliferative Basal"]
        SUBTYPES --> CLUST_CSV["output/phase5_validation/\ntcga_tnbc_multimodal_clusters.csv"]
    end

    subgraph STEP2 ["2. Supervised Surrogate Classifier Training & Validation (TCGA)"]
        CLUST_CSV & TCGA_RNA --> SHARED_GENES["Filter Shared Gene Space (G_shared, 4 TME Axes)"]
        SHARED_GENES --> TRAIN_SURROGATE["Train Transcriptomic Surrogate Classifier\n(Shrunken Nearest Centroid / Elastic Net)"]
        TRAIN_SURROGATE --> CV_BENCHMARKS["Repeated Stratified 5-Fold CV (100 Iterations)\n• Multiclass AUC > 0.85\n• Macro-F1 > 0.80\n• Brier Calibration < 0.15"]
        CV_BENCHMARKS --> SURROGATE_EVAL["output/phase5_validation/\nsurrogate_classifier_benchmarks.json"]
    end

    subgraph STEP3 ["3. Cross-Platform Transfer & Probabilistic Projection (METABRIC)"]
        TRAIN_SURROGATE & METABRIC --> HARMONIZE["Platform Harmonization Engine\n(Within-Cohort Rank Percentiles + Variance Scaling)"]
        HARMONIZE --> POSTERIOR["Compute Class Posteriors: P(Cluster | z_METABRIC)"]
        POSTERIOR --> ENTROPY_FILTER["Shannon Entropy Uncertainty Filter\nH(q) <= 0.85: High-Confidence Subtypes\nH(q) > 0.85: Ambiguous / Intermediate"]
        ENTROPY_FILTER --> MET_CSV["output/phase5_validation/\nmetabric_tnbc_survival_stratified.csv"]
    end

    subgraph STEP4 ["4. Dual-Track Clinical Survival Modeling (METABRIC, N = 673)"]
        MET_CSV --> TRACK1["Track 1: Direct Biomarker Validation\n• sFRP4 Continuous & Tertiles\n• Composite 6-Gene Desmoplastic Signature"]
        MET_CSV --> TRACK2["Track 2: Projected Multimodal TME Subtypes\n• Cluster 1 vs. Cluster 2 vs. Cluster 3\n• High-Confidence Subcohort vs. Intention-to-Treat"]
        
        TRACK1 & TRACK2 --> KM_ANALYSIS["Kaplan-Meier Estimation & Two-Sided Log-Rank Tests"]
        KM_ANALYSIS --> KM_PLOTS["Survival Curves & Risk Tables\noutput/phase5_validation/km_curves_os_rfs.png"]
        
        TRACK1 & TRACK2 --> COX_MULTIVAR["Multivariable Cox PH Regression\n(Adjusting for NPI, Age, Nodes, Chemo)"]
        COX_MULTIVAR --> PH_TEST["Grambsch-Therneau Schoenfeld Residual Diagnostics"]
        COX_MULTIVAR --> C_INDEX["Harrell's C-Index Concordance"]
        COX_MULTIVAR --> FOREST["output/phase5_validation/\ncox_hazard_ratios_forest.png"]
    end

    subgraph SUMMARY ["Phase 5 Master Deliverables"]
        CLUST_CSV & SURROGATE_EVAL & MET_CSV & KM_PLOTS & FOREST --> AUDIT_JSON["output/phase5_validation/\nphase5_execution_summary.json"]
    end
```

---

## 5. Technical Implementation Details & Script Pipeline

### Step-by-Step Script Pipeline:
* **Script**: `src/phase5_heterogeneity_validator.py`
* **Inputs**:
  * `output/phase1_cohort/tcga_tnbc_cohort_master.csv` (Discovery clinical & RNA master)
  * `output/phase1_cohort/metabric_tnbc_cohort_master.csv` (External validation cohort, $N = 673$)
  * `output/phase2_features/slide_spatial_metrics.csv` (WSI spatial architecture)
  * `output/phase4_niche_evaluation/spatial_niche_profiles.csv` (Discovered spatial niches)
  * `output/phase4_niche_evaluation/gene_signature_correlations.csv` (ESTIMATE and pathway scores)
  * `data/brca_metabric/data_mrna_illumina_microarray.txt` (Full METABRIC expression matrix for shared gene space)
* **Execution Flow**:
  1. **Multimodal Matrix Assembly**: Merge TCGA slide-level spatial features (STR, exclusion distances, CAF barrier density, Delaunay graphs) with RNA-Seq signature scores for all discovery patients ($N = 109$).
  2. **Consensus Clustering**: Run $1,000$ iterations of subsampling clustering across $K \in [2, 6]$; compute CDF areas and silhouette scores to resolve the 3 canonical TME phenotypes.
  3. **Supervised Transcriptomic Surrogate Training & Cross-Validation**:
     * Extract shared gene space $\mathcal{G}_{\text{shared}}$ across platforms structured into the 4 biological TME axes.
     * Train a Shrunken Nearest Centroid (PAM) classifier and Regularized Multinomial Logistic Regression model using TCGA multimodal cluster labels as ground truth.
     * Execute repeated stratified 5-fold cross-validation ($100$ iterations); record multiclass AUC, Macro-F1, balanced accuracy, and Brier calibration curves.
  4. **Platform Harmonization & METABRIC Projection**:
     * Apply within-cohort rank-based percentile transformations and variance rescaling.
     * Feed METABRIC expression profiles through the trained surrogate model to compute posterior class probabilities $\mathbf{P}_q = [P(C_1), P(C_2), P(C_3)]$.
     * Compute normalized Shannon entropy $H(q)$ to separate high-confidence subtype calls ($H \le 0.85$) from ambiguous border cases ($H > 0.85$).
  5. **Dual-Track Kaplan-Meier Survival Modeling**:
     * Compute product-limit survival estimates and risk tables for OS and RFS at 5, 10, and 15 years for both Track 1 (direct *sFRP4* / composite stroma) and Track 2 (projected TME subtypes).
     * Evaluate two-sided Log-Rank (Mantel-Cox) significance tests.
  6. **Multivariable Cox Proportional Hazards Regression**:
     * Fit multivariable models in `lifelines` adjusting for NPI, patient age, chemotherapy exposure, and lymph node status.
     * Execute Grambsch-Therneau tests on Schoenfeld residuals to verify the proportional hazards assumption.
     * Compute Harrell's $C$-index concordance and generate forest plots.
  7. **Deliverable Export**: Render vector publication figures and serialize comprehensive statistical audit summaries to `output/phase5_validation/`.

### Directory & Output File Schema:
```text
output/phase5_validation/
├── figures/
│   ├── km_curves_overall_survival.png          # High-res Kaplan-Meier OS curve with risk tables
│   ├── km_curves_relapse_free_survival.png     # High-res Kaplan-Meier RFS curve with risk tables
│   ├── consensus_clustering_cdf_delta.png      # Delta K and consensus matrix heatmaps
│   ├── surrogate_classifier_roc_cv.png         # TCGA 5-fold CV ROC curves and calibration plots
│   ├── metabric_entropy_distribution.png       # Shannon entropy distribution & confidence cutoff
│   ├── tme_cluster_phenotype_violins.png       # Spatial metric distributions across clusters
│   └── cox_hazard_ratios_forest.png            # Forest plot of univariable and multivariable aHRs
├── tables/
│   ├── tcga_tnbc_multimodal_clusters.csv       # Discovery cohort subtype assignments and z-scores
│   ├── surrogate_classifier_evaluation.csv     # 5-fold CV performance benchmarks (AUC, F1, Brier)
│   ├── metabric_tnbc_survival_stratified.csv   # METABRIC cohort with posteriors, entropy, and endpoints
│   ├── survival_endpoints_summary.csv          # 5-, 10-, and 15-year OS/RFS survival probabilities
│   ├── multivariable_cox_models.csv            # Coefficients, HR, 95% CI, Wald p-values, C-indices
│   └── schoenfeld_residual_diagnostics.csv     # Proportional hazards assumption test statistics
└── phase5_execution_summary.json               # Comprehensive audit log of Phase 5 execution
```

---

## 6. Phase 5 Defense Q&A: What Your Committee Will Ask

### Q1: "METABRIC does not provide Whole Slide Images or spatial cellular coordinates. How can you claim to validate a multimodal spatial TME subtype on an external cohort using only gene expression?"
> **Your Answer**: *"This is a key methodological consideration in translational pathology. METABRIC lacks histological slide scans, so spatial coordinates cannot be extracted directly. We addressed this explicitly: we did NOT simply take an arbitrary 6-gene score and assume it transferred the subtype. Instead, we formulated a **Supervised Transcriptomic Surrogate Transfer Framework**:
> 1. In TCGA, we defined the multimodal TME clusters by integrating WSI spatial geometry (STR, exclusion distances, Delaunay graphs) with transcriptomics.
> 2. We trained a supervised transfer classifier (Shrunken Nearest Centroid / PAM architecture) within TCGA using the 35 genes shared with METABRIC across four canonical biological axes (stroma/CAF, cytolytic immune, basal proliferation, TGF-β).
> 3. In repeated stratified 5-fold cross-validation in TCGA, the PAM surrogate achieved a **Macro AUC-ROC of 0.8429**, a **Macro-F1 of 0.6937**, a **Balanced Accuracy of 70.37%**, and a **Brier score of 0.1494**. While the model captures major axis variations, the Macro-F1 reflects that pure transcriptomics cannot perfectly duplicate spatial cell-cell geometry without some classification error.
> 4. When projecting onto METABRIC, we computed posterior probabilities and Shannon entropy to isolate 447 high-confidence classifications ($88.9\%$) and flag 56 ambiguous border cases ($11.1\%$).
> 5. In clinical testing, we analyzed both Track 1 (direct sFRP4 expression) and Track 2 (the projected subtype). While sFRP4 tertiles showed an exploratory trend toward shorter Relapse-Free Survival ($p = 0.0547$), the projected C1 subtype did not achieve statistical significance ($p = 0.5845$, multivariable aHR = 1.172, $p = 0.3989$). This demonstrates that while the surrogate classifier successfully maps shared expression patterns, direct spatial imaging on external cohorts will be necessary to definitively validate histological barrier phenotypes."*

### Q2: "How do you handle the severe cross-platform batch effects between TCGA (RNA-Seq) and METABRIC (Illumina Microarrays)?"
> **Your Answer**: *"We never perform direct absolute intensity comparisons between RNA-Seq read counts and microarray fluorescence. Instead, we use a two-tier harmonization strategy: First, we apply non-parametric, within-cohort rank-based percentile transformations, mapping expression values in both cohorts to a uniform $[0, 1]$ interval that preserves relative biological order regardless of instrument dynamic range. Second, rather than relying on a single gene probe, we evaluate multi-gene axis signatures (e.g., the 6-gene composite desmoplastic signature: SFRP4, ACTA2, FAP, COL1A1, COL3A1, PDGFRB) using standardized z-scores. Composite signatures average out probe-level noise and capture the co-regulated myofibroblastic program with greater fidelity across transcriptomic technologies."*

### Q3: "Isn't poor survival in *sFRP4*-high patients simply driven by advanced tumor stage or high Nottingham Prognostic Index (NPI)?"
> **Your Answer**: *"In our multivariable Cox Proportional Hazards regression on METABRIC, established clinical staging variables remained the dominant independent prognostic factors: the Nottingham Prognostic Index (NPI) was strongly prognostic (aHR = 1.456, 95% CI: [1.147, 1.847], $p = 0.0020$), as was the count of positive lymph nodes (aHR = 1.057, 95% CI: [1.019, 1.096], $p = 0.0031$). The projected C1 desmoplastic cluster showed an adjusted hazard ratio of 1.172 (95% CI: [0.811, 1.694]), but this did not achieve statistical significance ($p = 0.3989$). Although univariate sFRP4 tertile analysis showed an exploratory trend toward worse Relapse-Free Survival ($p = 0.0547$), our data do not establish the projected desmoplastic phenotype as an independent prognostic factor beyond standard clinical staging in this cohort."*

### Q4: "You hypothesized that *sFRP4*-high desmoplasia impairs chemotherapy efficacy. Does your survival data prove treatment resistance?"
> **Your Answer**: *"No, our survival modeling does not demonstrate treatment resistance. In our multivariable Cox model, adjuvant chemotherapy was included as a covariate (aHR = 1.012, $p = 0.9541$), and an interaction between chemotherapy and the C1 desmoplastic subtype was not established. The physical barrier hypothesis—that dense fibrillar collagen and elevated interstitial fluid pressure impair drug transport—is a mechanistic rationale supported by preclinical and spatial literature. Our clinical analysis in METABRIC evaluates long-term observational survival patterns, but prospective trials with pre- and post-treatment tissue biopsies would be required to test whether sFRP4-associated stroma causally impairs chemotherapy delivery in patients."*

### Q5: "How does your multimodal spatial TME clustering compare to established transcriptomic TNBC classifications like Lehmann's subtyping?"
> **Your Answer**: *"Lehmann's molecular taxonomy (BL1, BL2, IM, M, MSL, LAR) was derived entirely from bulk RNA-Seq of cell lines and tumor biopsies. Subsequent single-cell and histological studies demonstrated that the 'Mesenchymal-Stem Like' (MSL) and 'Mesenchymal' (M) subtypes do not represent distinct cancer cell programs, but rather bulk samples heavily infiltrated by non-malignant stromal cells. Our approach advances beyond Lehmann by integrating whole-slide spatial histology with transcriptomics: instead of treating stroma as an analytical confounder, we explicitly measure its spatial geometry—specifically quantifying the physical exclusion distance of lymphocytes and peritumoral CAF barrier density. This allows us to separate an active, immunogenic stroma from an immunosuppressive, desmoplastic barrier."*

### Q6: "What are the clinical and translational implications of your findings for future TNBC research?"
> **Your Answer**: *"Our findings should be viewed as exploratory and hypothesis-generating. Currently, immune checkpoint inhibitors produce durable responses in only 15% to 20% of unselected TNBC patients. Our spatial analysis in TCGA demonstrates that high sFRP4 is associated with dense peritumoral stroma and increased lymphocyte exclusion distances. While we hypothesized that this phenotype might identify patients who could benefit from stroma-remodeling therapies (such as TGF-β receptor or FAK inhibitors) prior to immunotherapy, our external survival modeling in METABRIC did not establish statistically significant outcome divergence for the transferred subtype. Therefore, these therapeutic concepts remain rational biological hypotheses that warrant investigation in prospective trials equipped with paired digital pathology, rather than established clinical conclusions."*

### Q7: "Why did you choose Relapse-Free Survival (RFS) in addition to Overall Survival (OS) as an endpoint in METABRIC?"
> **Your Answer**: *"Overall Survival in cohorts with over 15 to 20 years of follow-up is subject to competing risks of mortality from non-cancer causes, particularly in older patients (in METABRIC, 170 patients died of causes unrelated to breast cancer). Relapse-Free Survival specifically measures tumor-driven clinical failure—local breast recurrence or distant metastatic seeding. In our exploratory Track 1 analysis, sFRP4 tertiles showed a near-significant trend for RFS ($p = 0.0547$) and OS ($p = 0.0718$). Evaluating RFS allowed us to isolate recurrence events from non-cancer mortality, even though the projected subtype did not reach statistical significance."*
