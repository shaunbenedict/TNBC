# 🧬 Multimodal Spatial Pathology & *sFRP4* in Triple-Negative Breast Cancer (TNBC)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![TIAToolbox](https://img.shields.io/badge/TIAToolbox-Computational%20Pathology-brightgreen.svg)](https://tia-toolbox.dcs.warwick.ac.uk/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> An end-to-end computational pathology and multimodal bioinformatics framework integrating gigapixel Whole Slide Images (WSI), deep nuclear phenotyping, spatial graph topologies, pathology foundation models, and transcriptomics to decipher the tumor microenvironment (TME) and evaluate *sFRP4* as a spatial biomarker of immune exclusion in Triple-Negative Breast Cancer.

---

## 🔬 Core Idea & Biological Hypothesis

### The Clinical Problem
**Triple-Negative Breast Cancer (TNBC)** accounts for ~15–20% of all breast carcinomas and is characterized by the absence of Estrogen Receptor (ER < 1%), Progesterone Receptor (PR < 1%), and HER2 amplification. Lacking standard molecular targets for endocrine or anti-HER2 therapies, clinical management relies heavily on systemic chemotherapy and immune checkpoint inhibitors (anti-PD-1/PD-L1). However, patient responses vary drastically due to profound **tumor microenvironment (TME) spatial heterogeneity**.

### The Biological Hypothesis
* **Secreted Frizzled-Related Protein 4 (*sFRP4*)** is a secreted Wnt antagonist heavily expressed by **cancer-associated fibroblasts (CAFs)** and activated desmoplastic stroma.
* In aggressive TNBC, elevated *sFRP4* expression marks a dense, fibrotic extracellular matrix (ECM) barrier that physically impedes and excludes tumor-infiltrating lymphocytes (TILs) from direct contact with malignant epithelial nests (**immune-excluded phenotype**).
* By integrating **gigapixel WSI spatial cell graphs** with **paired *sFRP4* mRNA expression**, our pipeline objectively quantifies stroma-immune spatial dynamics, validates *sFRP4* as an interpretable spatial biomarker of desmoplasia, and evaluates its prognostic power across independent patient cohorts.

---

## 🗺️ End-to-End Pipeline Architecture

```mermaid
flowchart TD
    %% Step 1 & 2: Ingestion & QC
    subgraph S1_S2 ["1 & 2: Ingestion & Automated QC"]
        TCGA["TCGA-BRCA Data<br/>(Clinical, RNA-Seq, WSIs)"] --> ClinFilt["Filter Confirmed TNBC<br/>(ER-/PR-/HER2- & Basal-like)"]
        ClinFilt --> SlideCheck{"Slide Barcode QC"}
        SlideCheck -->|Diagnostic FFPE -DX1/-DX2| Keep["Approved Diagnostic WSIs"]
        SlideCheck -->|Frozen Sections -BS/-MS| Exclude["Excluded (Ice Artifacts)"]
    end

    %% Step 3 & 4: Tiling & Segmentation
    subgraph S3_S4 ["3 & 4: Tiling & HoVer-Net Phenotyping"]
        Keep --> TIA["TIAToolbox Tiling<br/>512x512 @ 20x (0.5 um/px)"]
        TIA --> Patches["Quality-Checked Tissue Patches"]
        Patches --> HoVerNet["HoVer-Net Nuclear Segmentation<br/>Horizontal & Vertical Gradients"]
        HoVerNet --> CellTypes["Segmented Cell Classes:<br/>• Neoplastic / Tumor<br/>• Stromal (CAFs)<br/>• Lymphocytes (TILs)<br/>• Endothelial"]
    end

    %% Step 5 & 6: Spatial Topologies & Metrics
    subgraph S5_S6 ["5 & 6: Spatial Graph Topology & TME Metrics"]
        CellTypes --> SpatialGraph["Spatial Topologies:<br/>Delaunay Triangulation & k-NN Networks"]
        SpatialGraph --> TMEMetrics["Quantitative TME Metrics:<br/>• Stromal-to-Tumor Ratio (STR)<br/>• iTIL vs. sTIL Ratio<br/>• TIL Infiltration Depth & Exclusion Dist.<br/>• CAF Barrier Density"]
    end

    %% Step 7: Foundation Model Embeddings
    subgraph S7 ["7: Deep Foundation Model Embeddings"]
        Patches --> ViT["Pathology Foundation ViT<br/>(Pretrained on >100M Histology Tiles: UNI / CONCH)"]
        ViT --> Embeddings["1024-D Architectural & ECM Embeddings"]
    end

    %% Step 8 & 9: Multimodal Integration & Spatial Biomarkers
    subgraph S8_S9 ["8 & 9: Multimodal sFRP4 Integration & Spatial Biomarkers"]
        Embeddings & TMEMetrics --> MultiModal["Multimodal Integration<br/>• Regularized Spatial Regression (Elastic Net)<br/>• Weakly-Supervised Attention-MIL"]
        TCGA --> sFRP4["sFRP4 mRNA Expression<br/>(Continuous log2(RSEM+1) & Tertiles)"]
        sFRP4 --> MultiModal
        MultiModal --> Heatmaps["WSI Attention Heatmaps & Signature Tilings<br/>(Histological Ground-Truthing on CAF Desmoplasia)"]
    end

    %% Step 10: External Validation
    subgraph S10 ["10: External Validation & Clinical Survival"]
        Heatmaps & MultiModal --> METABRIC["Independent External Validation: METABRIC (n=673)<br/>• Multimodal Consensus Clustering (TNBC Subtypes)<br/>• Kaplan-Meier & Multivariate Cox Proportional Hazards"]
    end
```

---

## 📋 Our 10-Step Approach

### 1. Pathology & Clinical Data Extraction from TCGA
* Curate clinically verified **Triple-Negative Breast Cancer (TNBC)** cases from the **TCGA-BRCA Pan-Cancer Atlas**.
* Strict clinical criteria applied:
  * **ER < 1%**, **PR < 1%**, and **HER2 Negative** (IHC 0, 1+, or 2+ with non-amplified FISH).
  * Harmonized with intrinsic molecular subtyping (**PAM50 Basal-like / Claudin-low**), isolating biologically homogeneous cohorts.
* Link patient clinical records, whole slide image file identifiers, and bulk RNA-Seq transcriptomic expression matrices into standardized databases.

### 2. Automated Quality Control & Frozen Section Exclusion
* TCGA Whole Slide Images are split by tissue preservation and specimen barcode:
  * **Diagnostic FFPE Resections (`-01Z-00-DX*` / `-01A-01-TS*`)**: Formalin-Fixed Paraffin-Embedded primary resections offering preserved cellular architecture, sharp nuclear chromatin, and no thermal distortion.
  * **Frozen Sections (`-BS*` / `-MS*`)**: Rapid frozen biospecimens with severe freezing artifacts (ice-crystal clefts, nuclear bubbling, cell retraction).
* **Automated Filter**: All frozen section slides are automatically flagged and excluded. Only pristine diagnostic FFPE slides are advanced to segmentation to prevent corrupted cell borders.
* Background tissue masking using Otsu thresholding and HSV color saturation eliminates glass background, coverslip bubbles, and surgical pen markings.

### 3. WSI Patch Generation with TIAToolbox ($512\times 512$)
* Process gigapixel slides using **TIAToolbox** at native $20\times$ objective magnification ($0.5\,\mu\text{m/pixel}$).
* Slide tiling generates non-overlapping **$512\times 512$ pixel patches**.
* Automated edge and cellularity filtering discards empty background and out-of-focus tiles, creating a compact patch directory per slide.

### 4. Nuclear Segmentation & Cell Classification via HoVer-Net
* Standard bounding-box detectors (e.g., YOLO) fail in hypercellular TNBC with overlapping cell clusters.
* We employ **HoVer-Net** (Horizontal and Vertical distance gradients), which models distance vectors from nuclear centroids to separate overlapping nuclei at single-pixel precision.
* Simultaneously performs 4-class nuclear phenotyping:
  1. **Neoplastic / Epithelial cells** (Malignant tumor cells)
  2. **Stromal cells** (Fibroblasts / Cancer-Associated Fibroblasts [CAFs])
  3. **Lymphocytes & Plasma cells** (Tumor-Infiltrating Lymphocytes [TILs])
  4. **Endothelial cells** (Vascular microvessels)

### 5. Spatial Triangulation Graphs & $k$-NN Proximity Networks
* From segmented nuclear centroids $(x_i, y_i)$, spatial networks are constructed:
  * **Delaunay Triangulation Graphs**: Characterizes cellular packing geometry, tissue density, and local neighborhood boundaries.
  * **$k$-Nearest Neighbor ($k$-NN) Networks**: Quantifies local cell-type microenvironments across varying radii ($k \in \{5, 10, 20\}$).
  * **Bipartite Proximity Graphs**: Direct spatial edges between immune cells (TILs) and stromal fibroblasts (CAFs).

### 6. Quantitative TME Spatial Architecture Metrics
From the spatial networks, we extract interpretable, mathematically rigorous tumor microenvironment metrics:
* **Stromal-to-Tumor Ratio (STR)**: Proportion of stromal area and cell counts relative to total tumor cellularity.
* **Intratumoral TILs (iTILs) vs. Stromal TILs (sTILs)**: Ratio of lymphocytes penetrating malignant epithelial nests vs. those sequestered within surrounding stroma.
* **TIL Infiltration Depth & Exclusion Distance**: Minimum Euclidean distance from each TIL centroid to the nearest tumor nest perimeter ($\min_{j \in \text{Tumor}} \| \mathbf{x}_{\text{TIL}} - \mathbf{x}_j \|_2$).
* **CAF Barrier Density**: Local spatial density of fibroblasts along the invasive tumor-stroma boundary (peritumoral fibroblast cuffing).

### 7. Architectural Deep Feature Embeddings via Foundation ViT (>100M Tiles)
* While HoVer-Net extracts cellular counts and coordinates, tissue architecture (e.g., collagen fiber orientation, ECM remodeling) is captured via state-of-the-art **Pathology Vision Transformers (ViT)** pretrained on **>100 million histology tiles** (e.g., Mahmood Lab's `UNI` / `CONCH`).
* Generates rich 1024-D feature representations for every $512\times 512$ patch, capturing macro-architectural context complementary to graph metrics.

### 8. Multimodal *sFRP4* mRNA Expression Integration *(Active Research)*
* Extract continuous *sFRP4* mRNA expression normalized to $\log_2(\text{RSEM} + 1)$.
* **Dual-Track Modeling**:
  * **Track A (Interpretable Spatial Regression)**: Spearman rank correlation and Elastic Net regularized regression to identify which spatial TME metrics (e.g., CAF barrier density, TIL exclusion distance) predict *sFRP4* levels.
  * **Track B (Weakly-Supervised Attention-MIL)**: Bag-level Multiple Instance Learning (Attention-MIL / CLAM) where slide-level *sFRP4* status trains patch attention weights:
    $$a_i = \frac{\exp\left(\mathbf{w}^T \left(\tanh(\mathbf{V}\mathbf{h}_i^T) \odot \text{sigm}(\mathbf{U}\mathbf{h}_i^T)\right)\right)}{\sum_{j=1}^N \exp\left(\mathbf{w}^T \left(\tanh(\mathbf{V}\mathbf{h}_j^T) \odot \text{sigm}(\mathbf{U}\mathbf{h}_j^T)\right)\right)}$$
  * Continuous prediction is complemented by tertile classification (Top 33% *sFRP4*^High vs. Bottom 33% *sFRP4*^Low), avoiding noisy median-split boundaries.
* *Active Research Focus*: Cross-attention multimodal fusion transformers fusing graph topological descriptors and ViT architectural embeddings into a unified patient representation.

### 9. Spatial Biomarkers, Attention Heatmaps & Signature Tilings
* **WSI Attention Heatmaps**: Patch attention weights $a_i$ are projected back onto slide $(x, y)$ coordinates to visualize whole-slide regions driving molecular predictions.
* **Histological Ground-Truthing**: High-attention tiles ($a_i > 90\text{th percentile}$) are overlaid with HoVer-Net segmentations to verify whether the model is attending to biological CAFs, desmoplasia, and collagen bands.
* **Transcriptomic Signature Corroboration**: Correlate *sFRP4* and high-attention patches with established gene expression signatures:
  * **ESTIMATE** Stromal and Immune Scores.
  * **CAF Markers**: *ACTA2* ($\alpha$-SMA), *FAP*, *COL1A1*, *VIM*.
  * **TGF-$\beta$ Signaling & Epithelial-Mesenchymal Transition (EMT)** pathways.

### 10. External Clinical Validation & Survival Modeling via METABRIC *(Active Research)*
* Independent external validation on the **METABRIC TNBC cohort** ($n = 673$ patients with mature long-term clinical follow-up >10–15 years).
* **Multimodal Consensus Clustering**:
  * Discover recurrent TNBC microenvironment subtypes:
    1. *sFRP4*^High Desmoplastic-Excluded (Dense CAF encapsulation, excluded TILs, aggressive).
    2. *sFRP4*^Low Immunogenic-Inflamed (High iTILs, minimal stroma, favorable prognosis).
    3. *sFRP4*^Low Proliferative Basal (High mitotic rate, epithelial sheets).
* **Survival Modeling**:
  * Kaplan-Meier survival curves with log-rank testing for Overall Survival (OS) and Relapse-Free Survival (RFS).
  * Multivariate Cox Proportional Hazards regression adjusting for clinical confounders (Age, Nottingham Prognostic Index [NPI], tumor size, and nodal status).

---

## 📂 Repository Structure

```
TNBC/
├── README.md                          # Project overview, 10-step approach & quickstart
├── DEFENSE_HANDBOOK.md                # Comprehensive thesis/defense guide with Q&A
├── PHASE1_EXPLANATION.md              # Technical specifications for Phase 1 cohort curation
├── requirements.txt                   # Environment and library dependencies
├── src/
│   ├── __init__.py
│   ├── phase1_cohort_curation.py      # TCGA & METABRIC cohort filter, sFRP4 extraction, slide QC
│   └── phase1_wsi_downloader.py       # Automated missing WSI retrieval via GDC Client
├── tools/
│   └── gdc-client.exe                 # Official NCI GDC data transfer tool
├── data/                              # Raw cohort matrices and clinical files (git-ignored)
│   ├── brca_tcga_pan_can_atlas_2018/  # TCGA Pan-Cancer Atlas clinical & molecular data
│   ├── brca_metabric/                 # METABRIC clinical & microarray expression data
│   └── wsi/                           # Downloaded Whole Slide Images (.svs)
└── output/
    └── phase1_cohort/                 # Curation outputs & master analytical tables
        ├── tcga_tnbc_cohort_master.csv
        ├── metabric_tnbc_cohort_master.csv
        ├── wsi_quality_control_report.csv
        └── phase1_cohort_summary.json
```

---

## ⚙️ Setup and Installation

### 1. Prerequisites
* **Python 3.10+**
* **OpenSlide**: Whole slide processing relies on native OpenSlide C libraries:
  * **Windows**: Download [OpenSlide Windows Binaries](https://openslide.org/download/) and add `bin/` to your system `PATH`, or use `openslide-bin` included in `requirements.txt`.
  * **Linux**: `sudo apt-get install openslide-tools`
  * **macOS**: `brew install openslide`

### 2. Environment Setup
Clone the repository and install dependencies:
```bash
git clone https://github.com/shaunbenedict/TNBC.git
cd TNBC

# Create virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Environment Variables (Optional for Foundation Models)
If using Hugging Face Hub hosted pathology foundation models (`MahmoodLab/UNI` or `CONCH`), create a `.env` file in the root directory:
```env
HF_TOKEN=your_huggingface_user_access_token
```

---

## 🚀 Quickstart & Pipeline Execution

### Phase 1: Cohort Selection, Harmonization & Slide QC
Run the end-to-end Phase 1 cohort curation to parse TCGA and METABRIC datasets, audit local slides, and generate master analysis tables:
```bash
python src/phase1_cohort_curation.py
```
Outputs generated in `output/phase1_cohort/`:
* `tcga_tnbc_cohort_master.csv`: Harmonized TCGA TNBC cohort with paired continuous and tertile *sFRP4* expression.
* `metabric_tnbc_cohort_master.csv`: Independent validation cohort with long-term survival metrics.
* `wsi_quality_control_report.csv`: Slide dimensions, MPP resolution, and diagnostic vs. frozen section classification.
* `gdc_manifest_missing_tnbc.txt`: GDC manifest for any missing cohort WSIs.

### Missing Slide Automated Recovery (GDC Client)
To download missing diagnostic WSIs directly using the multi-threaded GDC client:
```bash
python src/phase1_wsi_downloader.py
```

---

## 🔬 Active Research Areas

* [ ] **Multimodal Fusion Architectures**: Comparing Early vs. Late vs. Cross-Attention Fusion of HoVer-Net spatial topology graphs with Foundation ViT (UNI) embeddings.
* [ ] **Spatial Transcriptomic Validation**: Comparing bulk RNA-seq deconvolution with 10x Visium / CosMx breast spatial transcriptomics datasets.
* [ ] **METABRIC Cross-Platform Harmonization**: Refining z-score normalization and single-sample Gene Set Enrichment Analysis (ssGSEA) to map WSI spatial signatures across microarray cohorts.

---

## 📖 Key Documentation

* [Phase 1 Explanation](file:///c:/Users/sshau/Documents/TNBC/PHASE1_EXPLANATION.md): In-depth walkthrough of clinical filtering, *sFRP4* tertiles, and GDC slide QC.
* [Defense Handbook](file:///c:/Users/sshau/Documents/TNBC/DEFENSE_HANDBOOK.md): Comprehensive defense answers, mathematical formulas, and biological justifications.
