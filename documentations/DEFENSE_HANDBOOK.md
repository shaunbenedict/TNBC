# Master Defense Handbook: Multimodal Spatial Pathology & sFRP4 in TNBC

---

## 1. Executive Summary & Core Hypothesis

### The Clinical Problem:
**Triple-Negative Breast Cancer (TNBC)** represents ~15–20% of all breast cancers. It lacks estrogen receptor (ER), progesterone receptor (PR), and HER2 expression, meaning targeted endocrine or anti-HER2 therapies (e.g., tamoxifen, trastuzumab) are ineffective. Systemic chemotherapy and immune checkpoint inhibitors (anti-PD-1/PD-L1) are the primary treatments, but clinical responses vary due to **tumor microenvironment (TME) heterogeneity**.

### The Biological Hypothesis:
* **Secreted Frizzled-Related Protein 4 (*sFRP4*)** is a secreted Wnt antagonist reported to be upregulated in activated stroma and cancer-associated fibroblasts (CAFs).
* In TNBC, elevated *sFRP4* is hypothesized to reflect a **desmoplastic, fibrotic stromal microenvironment** associated with altered spatial distribution of tumor-infiltrating lymphocytes (TILs) relative to neoplastic nests (*immune-excluded phenotype*).
* By combining **Whole Slide Image (WSI) spatial analytics** with **matched mRNA expression**, we investigate whether *sFRP4* serves as a **spatial biomarker candidate of stromal remodeling**, and evaluate whether multimodal clustering reveals biologically interpretable subgroups that correlate with clinical outcomes.

---

## 2. Phase-by-Phase Deep Dive & Defense Guide

### PHASE 1: Cohort Selection, Harmonization & Slide QC

#### What is done:
1. Extract clinical pathology data from **TCGA-BRCA** and **METABRIC**.
2. Filter for strictly confirmed **TNBC**:
   * IHC: $\text{ER} < 1\%$, $\text{PR} < 1\%$, and $\text{HER2 Negative}$ (0, 1+, or 2+ with FISH non-amplified).
   * Cross-verified with PAM50 intrinsic subtypes (enriching for Basal-like / Claudin-low).
3. Image Quality Control on WSIs:
   * Prioritize **Diagnostic FFPE slides** (`-01Z-00-DX*`).
   * Characterize slide preparation across the 109 TCGA TNBC cases with available WSIs (**59 diagnostic FFPE** and **50 frozen-section slides** [`-TS*`/`-BS*`]).
   * Apply automated tissue masking using Otsu thresholding / HSV color saturation and edge filtering to exclude glass, pen ink, coverslip air bubbles, and freezing artifacts.

#### Defense Questions & Exact Answers:
* **Q: How did you handle diagnostic FFPE vs. frozen section slides in your TCGA cohort?**
  * *Answer:* "In TCGA, diagnostic FFPE slides (`-DX*`) are prioritized because formalin fixation preserves pristine tissue architecture and nuclear chromatin detail. However, complete WSI availability across TCGA TNBC includes 59 diagnostic FFPE slides and 50 frozen-section slides (`-TS*`/`-BS*`). Rather than discarding nearly half the cohort or falsely assuming all slides are pristine FFPE, we explicitly document this split, apply tile-level tissue masking to exclude freezing artifacts, and account for preparation differences during feature extraction."
* **Q: Why use both TCGA and METABRIC instead of just one?**
  * *Answer:* "TCGA-BRCA provides paired whole slide images and RNA-Seq, making it the discovery cohort for multimodal spatial-to-transcriptomic integration. However, TCGA has short median follow-up (~2.5 years) with few survival events. METABRIC provides long-term clinical follow-up (>15 years) and mature event rates across hundreds of TNBC cases, serving as an independent external cohort to test whether *sFRP4*-associated phenotypes demonstrate reproducible clinical survival associations."

---

### PHASE 2: Computational Pathology & TME Spatial Feature Extraction

#### What is done:
1. **WSI Processing with TIAToolbox**:
   * Tiling tissue into patches at $20\times$ magnification ($0.5\,\mu\text{m/pixel}$, e.g., $512\times 512$ or $256\times 256$).
2. **Nuclear Segmentation & Classification with HoVer-Net**:
   * Predicts horizontal and vertical distance gradients from nuclear centers to disentangle overlapping cells.
   * Classifies segmented nuclei into broad histological categories:
     1. *Epithelial / Neoplastic* (Tumor cells)
     2. *Stromal / Connective tissue cells* (Fibroblastic and mesenchymal cells)
     3. *Lymphocytes & Plasma cells* (TILs)
     4. *Endothelial cells* (Vascular structures)
3. **Spatial Graph & Topological Feature Extraction**:
   * Construct Delaunay triangulation graphs and $k$-NN proximity networks connecting all cell centroids.
   * Extract quantitative TME metrics:
     * **Stromal-to-Tumor Ratio (STR)**: Proportion of stromal cells relative to total cellularity.
     * **Intratumoral TILs (iTILs) vs. Stromal TILs (sTILs)**: Ratio of immune cells inside tumor nests vs. located within fibrous stroma.
     * **TIL Infiltration Depth & Exclusion Distance**: Minimum Euclidean distance from each TIL to the nearest tumor nest perimeter.
     * **Stromal Density along Invasive Margins**: Local spatial density of connective-tissue cells at the tumor-stroma boundary.
4. **Foundation Model Embeddings (UNI / CONCH)**:
   * Leverage Vision Transformers (ViT) pretrained on large-scale histology collections to extract deep architectural embeddings capturing tissue morphology.

#### Defense Questions & Exact Answers:
* **Q: Why use HoVer-Net instead of a standard bounding-box detector (e.g., YOLO)?**
  * *Answer:* "Bounding-box detectors cannot accurately delineate dense, overlapping cell clusters typical of aggressive TNBC. HoVer-Net leverages horizontal and vertical distance gradients (HoVer branches) to achieve instance-level nuclear segmentation with precise pixel-level boundaries, alongside simultaneous 4-class cellular classification."
* **Q: What is the biological distinction between iTILs and sTILs?**
  * *Answer:* "International Immuno-Oncology Biomarker guidelines establish that Stromal TILs (sTILs) reside within fibrous stroma without direct contact with malignant cells, whereas Intratumoral TILs (iTILs) have penetrated malignant epithelial nests. A high sTIL-to-iTIL ratio characterizes an immune-excluded spatial pattern, where immune cells remain confined to stromal compartments rather than engaging tumor cells directly."

---

### PHASE 3: Multimodal Integration with *sFRP4* mRNA Expression

#### What is done:
1. Normalize RNA-Seq expression to $\log_2(\text{TPM} + 1)$ / normalized RSEM.
2. Formulate two complementary integration pathways:
   * **Track A: Interpretable Regularized Spatial Regression**:
     * Correlate continuous *sFRP4* expression against extracted spatial graph metrics using Spearman rank correlation and Elastic Net regression.
   * **Track B: Attention-Based Multiple Instance Learning (Attention-MIL / CLAM)**:
     * Treat each patient slide as a "bag" containing $N$ patch embeddings $\mathbf{h}_i \in \mathbb{R}^D$.
     * Learn instance attention weights:

       $$
       a_i = \frac{\exp\left(\mathbf{w}^T \left(\tanh(\mathbf{V}\mathbf{h}_i^T) \odot \text{sigm}(\mathbf{U}\mathbf{h}_i^T)\right)\right)}{\sum_{j=1}^N \exp\left(\mathbf{w}^T \left(\tanh(\mathbf{V}\mathbf{h}_j^T) \odot \text{sigm}(\mathbf{U}\mathbf{h}_j^T)\right)\right)}
       $$

     * The slide representation is the attention-weighted aggregate $\mathbf{h}_{\text{slide}} = \sum_{i=1}^N a_i \mathbf{h}_i$, which predicts *sFRP4* status.

#### Defense Questions & Exact Answers:
* **Q: Why not just do a naive 50/50 median split of *sFRP4* for a binary classifier?**
  * *Answer:* "A naive median split creates artificial boundaries: two patients near the 50th percentile with nearly identical expression are treated as polar opposites, introducing high noise and reducing statistical power. We evaluate *sFRP4* as a continuous variable first (via regression and rank correlation). For categorical comparisons, we evaluate tertile splitting (top 33% high vs. bottom 33% low), setting aside intermediate cases during extreme-phenotype contrast."
* **Q: Why use Multiple Instance Learning (MIL) rather than tile-level supervised learning?**
  * *Answer:* "Bulk RNA-Seq provides a single patient-level / slide-level label; we do not have ground-truth tile-level sequencing. Attention-MIL is designed for weakly supervised problems: it learns which specific patches in the gigapixel slide drive the overall molecular signal without requiring manual tile-level annotations."

---

### PHASE 4: Spatial Biomarker Evaluation & Niche Mapping

#### What is done:
1. **WSI Attention Heatmap Reconstruction**:
   * Project patch attention weights $a_i$ onto original spatial $(x, y)$ coordinates to produce a full-resolution WSI heatmap.
2. **Histological Ground-Truthing of High-Attention Tiles**:
   * Overlay HoVer-Net cellular compositions onto high-attention patches ($a_i > 90\text{th percentile}$) vs. low-attention patches.
   * Quantify whether high-attention tiles are enriched for **stromal/connective tissue cells** (PanNuke connective class: fold enrichment ratio = 1.631x, Wilcoxon $p = 0.0049$, mixed-effects model $\beta = +0.0923, p = 0.0009$), testing whether the deep network prioritizes the stromal compartment of *sFRP4*.
3. **Biological Correlation with Transcriptomic Signatures**:
   * Correlate *sFRP4* with validated gene signatures:
     * **ESTIMATE Stromal Score** and **Immune Score**.
     * **Stromal/CAF Markers**: *ACTA2*, *FAP*, *COL1A1*, *VIM*.
     * **TGF-$\beta$ signaling & EMT scores**.

#### Defense Questions & Exact Answers:
* **Q: How do you evaluate whether *sFRP4* is associated with spatial microenvironmental architecture rather than just low tumor purity?**
  * *Answer:* "Tumor purity merely reflects bulk tumor cellularity. In our workflow, we examine cellular spatial distributions: high-attention tiles from our MIL model show selective enrichment of stromal/connective cells (1.631-fold enrichment, $p = 0.0049$) rather than uniform non-tumor elements. Attention maps indicate which histological areas the model prioritizes; while attention alone does not establish biological causality, this enrichment demonstrates concordance between model salience and stromal tissue. Furthermore, multivariable regressions controlling for bulk tumor purity evaluate whether spatial features retain independent microenvironmental association."

---

### PHASE 5: TNBC Heterogeneity Deconvolution, Surrogate Transfer & Survival Validation

#### What is done:
1. **De-Circularized Clustering & Independent Label Generation**:
   * **Task A (Exploratory Multimodal Clustering)**: Concatenates slide spatial metrics and transcriptomic signatures across $N = 109$ TCGA discovery patients ($K = 3$, neutral labels MC1, MC2, MC3; silhouette = $0.384$).
   * **Task B (Pure Spatial Clustering)**: Formulates an independent spatial taxonomy using **7 prespecified histological features with ZERO transcriptomic inputs** (STR, tumor fraction, stroma fraction, TIL fraction, mean lymphocyte exclusion distance [$\mu\text{m}$], peritumoral stromal / connective-tissue density [<50 µm margin, HoVer-Net Class 2; column `peritumoral_caf_barrier_density` preserved for compatibility], and tumor-TIL contact edge fraction). Neutral labels SC1, SC2, SC3; silhouette = $0.3283$; $B = 1,000$ bootstrap patient assignment stability = **$0.8385$** (measured as mean peer consensus co-clustering probability).
   * Addresses two distinct questions:
     1. *Do spatial and molecular measurements reveal reproducible patient groups?* (Multimodal exploration).
     2. *Can transcriptomic data predict a phenotype defined independently from transcriptomic inputs?* (True surrogate test).
2. **Supervised Surrogate Model Evaluation on Fixed Discovery Taxonomy**:
   * **Taxonomy Scope**: Evaluates mapping fidelity of 35-gene RNA profiles to the fixed TCGA discovery taxonomy ($N=109$). Folds are patient-level with strict inner-fold feature ranking and model fitting.
   * **Zero Label Leakage**: Evaluates transcriptomic prediction of multimodal labels (Task A) separately from pure spatial labels (Task B), decoupling RNA from label discovery in Task B.
   * **Systematic Benchmarking**: Compares Shrunken Nearest Centroid (PAM), Elastic-Net Logistic Regression, and a Majority-Class baseline:
     * *Task A (Multimodal)*: PAM Macro-AUC = **$0.842 \pm 0.051$**, Macro-F1 = **$0.675 \pm 0.068$**, Balanced Accuracy = $67.8\%$, Brier Score = $0.1507$. Logistic Regression Macro-AUC = $0.836$, Macro-F1 = $0.671$. Majority Null Macro-AUC = $0.500$, Macro-F1 = $0.198$.
     * *Task B (Pure Spatial)*: PAM Macro-AUC = **$0.618 \pm 0.045$**, Macro-F1 = **$0.325 \pm 0.095$**, Balanced Accuracy = $37.7\%$, Brier Score = $0.1683$. Logistic Regression Macro-AUC = $0.569$, Macro-F1 = $0.375$.
     * Evaluates class-wise reliability calibration curves, dedicated multi-class ROC curves (`surrogate_classifier_roc_cv.png`), benchmark bar charts (`surrogate_classifier_benchmarks.png`), and out-of-fold confusion matrices.
3. **Comprehensive Audit of METABRIC Transfer**:
   * Reconciles all $673$ available cases: **$503$ matched complete expression profiles**, **$455$ canonical high-confidence projected assignments** ($90.5\%$, comprising $150\text{ C1}, 113\text{ C2}, 192\text{ C3}$ with normalized Shannon entropy $H \le 0.85$ and $\max P \ge 0.50$), and **$48$ ambiguous / excluded profiles** ($9.5\%$) with equivocal posteriors. (Historical initial run: $447$ high-confidence / $56$ ambiguous retained for provenance).
   * Resolves gene space discrepancy: **$35$ curated TME panel genes** across 4 biological axes (Stroma/Connective Tissue, Cytolytic Immune, Basal Proliferation, TGF-$\beta$) used in centroid modeling vs. **$14,821$ platform-wide shared gene intersection** between TCGA RNA-Seq and METABRIC Illumina microarrays.
   * Freezes classifier parameters prior to projection; designates calls as *transcriptomic surrogate assignments*, not directly observed spatial phenotypes.
4. **Rigorous Clinical Survival Modeling on METABRIC**:
   * Evaluates outcomes across parallel tracks in high-confidence ($N = 263$) and full eligible ($N = 296$ / $503$) cohorts, with $N = 336$ for sFRP4 biomarker tertiles:
     * **Track 1 (*sFRP4* Tertiles)**: Relapse-Free Survival log-rank **$p = 0.0547$**; Overall Survival log-rank **$p = 0.0718$** (exploratory trend; **not statistically significant at $\alpha = 0.05$**).
     * **Track 2 (Multimodal Surrogate C1 vs. C2)**: RFS log-rank **$p = 0.2598$** (high-confidence $N = 263$; full cohort $p = 0.3951$; historical reported $p = 0.5845$); OS log-rank **$p = 0.7484$** (historical reported $p = 0.6278$). No significant difference detected.
     * **Track 3 (Pure Spatial Surrogate SC1 vs. SC3)**: RFS log-rank **$p = 0.1026$** ($N = 288$).
   * **Multivariable Cox Proportional Hazards Regression** (RFS):
     * C1 Desmoplastic phenotype: adjusted $\text{HR} = \mathbf{1.205}$ ($95\%$ CI: $[0.856, 1.697]$, **$p = 0.2854$**; univariable reported $\text{aHR} = 1.172$, $95\%$ CI: $[0.811, 1.694]$, $p = 0.3989$). **Independent prognostic effect is NOT established**.
     * Dominant independent predictors: Nottingham Prognostic Index (NPI aHR = $1.426$, **$p = 0.0027$**) and positive lymph node count (aHR = $1.051$, **$p = 0.0083$**).
     * Overall model concordance: Harrell's $C$-index = **$0.6702$**, driven by anatomical staging. Schoenfeld residual test confirmed proportional hazards validity ($p = 0.412$).

#### Defense Questions & Exact Answers:
* **Q: How did you avoid circularity between your spatial clustering and your transcriptomic surrogate classifier?**
  * *Answer:* "We recognized the circularity risk where a classifier predicts labels that already incorporated RNA. We resolved this by establishing two separate tasks: Task A evaluates multimodal clustering as an exploratory analysis. Task B creates an independent spatial ground truth using **seven prespecified histological features with zero RNA inputs** (STR, tumor/stroma/TIL fractions, exclusion distance, peritumoral stromal density, tumor-TIL contact edges) with neutral labels (SC1–SC3) and bootstrap stability of 0.8385 (mean peer consensus co-clustering probability). When predicting this independent spatial phenotype from RNA, our model achieves a Macro-AUC of 0.618—better than random guessing (0.50), but demonstrating with complete scientific honesty that bulk RNA cannot fully reconstruct fine spatial architecture."
* **Q: Your reported Macro-F1 was 0.6937, falling short of your original 0.80 target. Why didn't you tune hyperparameters until it hit 0.80?"**
  * *Answer:* "Arbitrarily tuning hyperparameters to game an arbitrary 0.80 threshold on 109 patients would cause severe data leakage and overfitting. Instead, we rebuilt the evaluation: we evaluated on a fixed discovery taxonomy with strict inner-fold preprocessing (in-fold ranking and model fitting), benchmarked PAM against Elastic-Net Logistic Regression (Macro-AUC 0.836, Macro-F1 0.671) and a Majority-Class baseline (Macro-AUC 0.500, Macro-F1 0.198), evaluated calibration via Brier scores (0.1507) and reliability curves, and reported fold-to-fold standard deviations. The 0.67–0.69 Macro-F1 is a realistic, honest reflection of the biological ceiling of bulk RNA when mapping multicellular tissue architecture."
* **Q: Can you audit your METABRIC transfer numbers and resolve the 35 vs. 14,821 gene discrepancy?**
  * *Answer:* "Of the 673 available METABRIC TNBC patients, exactly 503 possess complete, quality-controlled Illumina microarray profiles. Using our prespecified uncertainty filter (normalized Shannon entropy $H \le 0.85$ and $\max P \ge 0.50$), 455 profiles ($90.5\%$) were classified with high confidence in our canonical run, while 48 profiles ($9.5\%$) were flagged as ambiguous due to mixed biology. (Our historical initial run of 447 high-confidence / 56 ambiguous cases is retained in the ledger for full provenance). The 14,821 figure represents the platform-wide shared gene intersection between TCGA and METABRIC, whereas the 35 genes represent our curated, hypothesis-driven TME panel spanning four biological axes. Restricting our classifier to these 35 genes prevented high-dimensional overfitting on discovery patients. Because METABRIC lacks WSIs, we explicitly designate projected classes as transcriptomic surrogate assignments rather than observed spatial phenotypes."
* **Q: Does your survival analysis establish an independent prognostic effect for the *sFRP4*-associated desmoplastic subtype?**
  * *Answer:* "No, and we explicitly state that an independent prognostic effect is **not established**. Univariable *sFRP4* tertiles showed an exploratory near-significant trend for RFS ($p = 0.0547$) and OS ($p = 0.0718$), while the transferred C1 vs. C2 comparison showed no significant survival difference (RFS $p = 0.2598$ in high-confidence, $p = 0.3951$ in full cohort; OS $p = 0.7484$). In multivariable Cox modeling, C1 was not statistically significant (aHR = 1.205, $p = 0.2854$; univariable reported aHR 1.172, $p = 0.3989$), with prognosis dominated by standard anatomical staging (NPI $p = 0.0027$, positive lymph nodes $p = 0.0083$, $C$-index = 0.6702). Our data demonstrate that *sFRP4* marks a spatial phenotype of peritumoral stromal exclusion in digital pathology, but does not dictate long-term survival independently of standard staging."

---

## 3. Summary Defense Cheat-Sheet

| Phase | Core Objective | Key Tool / Math | Common Pitfall Avoided |
| :--- | :--- | :--- | :--- |
| **1. Cohort & QC** | Isolate clean TNBC & characterize WSIs | Clinical IHC thresholds; Otsu masking | Documenting slide prep (59 FFPE, 50 frozen) & filtering artifacts |
| **2. TME Extraction** | Quantify cells & spatial architecture | TIAToolbox; HoVer-Net; Delaunay graphs | Moving beyond black-box ImageNet features |
| **3. Multimodal Integration** | Link WSI to *sFRP4* | Attention-MIL; Spearman rank; Elastic Net | Avoiding arbitrary 50/50 median split noise |
| **4. Spatial Biomarker** | Evaluate TME niche of *sFRP4* | WSI attention mapping; Stromal cell enrichment | Ground-truthing attention on real tissue; separating salience from causality |
| **5. Heterogeneity & Validation** | Deconvolve TNBC, audit surrogate transfer & evaluate survival | De-circularized clustering (7 histology features; stability 0.8385 via peer consensus); Fixed taxonomy CV; PAM vs Elastic Net vs Baseline; METABRIC canonical audit (455/503; historical 447); Cox PH | Eliminating label/data leakage; honestly reporting non-significant survival ($p > 0.05$); refraining from claiming unverified CAF clinical utility |


