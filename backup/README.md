# TNBC sFRP4 Histology & Molecular Profiling Pipeline

This repository contains a comprehensive pipeline for analyzing **Triple-Negative Breast Cancer (TNBC)**. The primary objective is to correlate the expression of **sFRP4** (Secreted Frizzled-Related Protein 4) with cellular/tissue microenvironment (TME) characteristics, protein abundances, and somatic mutations. 

The pipeline spans clinical cohort selection, molecular data mining, high-throughput digital pathology (Whole Slide Images), tissue stroma segmentation, deep learning feature extraction, and predictive machine learning models.

---

## 📋 Table of Contents
1. [Workflow & Architecture](#-workflow--architecture)
2. [Dataset Information](#-dataset-information)
3. [Script Directory & Entry Points](#-script-directory--entry-points)
4. [Required Patient Parameters](#-required-patient-parameters)
5. [Setup & Dependencies](#-setup--dependencies)
6. [Pipeline Output Structure](#-pipeline-output-structure)

---

## 🔄 Workflow & Architecture

The project is structured into three main modules:
```mermaid
graph TD
    A[cBioPortal API] -->|Query Receptor Status| B(Cohort Selection: TNBC Only)
    C[Local Data CSVs] -->|Extract Molecular Profiles| D(mRNA, Protein, Mutations)
    B --> E[GDC API]
    E -->|Fetch Slide Manifest| F[Download WSIs .svs]
    F --> G[Tiling & Quality Filtering]
    G --> H[Deep Learning Embeddings]
    G --> I[Tumor-Stroma Segmentation]
    H & I --> J[TME Spatial Features]
    D & J --> K[Spearman/Pearson Correlations]
    K --> L[XGBoost Prediction Model]
```

### 1. Clinical Cohort Selection
Using the cBioPortal API, patients from the TCGA Breast Invasive Carcinoma study (`brca_tcga`) are evaluated. Only patients showing negative status for all three breast cancer receptors (Estrogen Receptor, Progesterone Receptor, and HER2) are selected to form the **TNBC cohort**.

### 2. Molecular Data Aggregation
The pipeline extracts matched mRNA expression levels for **SFRP4** and cross-references them against local reverse-phase protein array (RPPA) expression levels and somatic mutation tables. 

### 3. Digital Pathology & Tissue Profiling (WSI)
For patients in the TNBC cohort, Whole Slide Images (WSIs) are dynamically queried from the Genomic Data Commons (GDC) API.
* **Tiling**: Slides are tiled into non-overlapping $2000 \times 2000$ pixel patches.
* **Quality Control**: Patches are filtered to keep only cell-rich, non-empty tissue (using grayscale standard deviation and threshold-based tissue fraction metrics).
* **Deep Feature Extraction**: Patches are embedded into $2048$-dimensional feature representations using deep learning models (UNI, CTransPath, or ResNet50).
* **TME Segmentation**: Tissues are segmented into tumor and stroma compartments (via color separation or U-Net) to calculate the Tumor-Stroma Ratio (TSR).
* **Radiomics & Spatial Graphs**: PyRadiomics extracts high-dimensional textures, and spatial Nearest Neighbor graphs assess the clustering and entropy of tissue structure.

### 4. Correlation & Predictive Modeling
* Spearman rank correlation detects visual features in H&E slides that significantly covary with sFRP4 expression.
* XGBoost classifies patients into sFRP4-High vs. sFRP4-Low expression categories based on the extracted image metrics.

---

## 📊 Dataset Information

The project utilizes data from the **TCGA Breast Invasive Carcinoma (BRCA) PanCancer Atlas (2018)**.
* **`data/data_mrna_seq_v2_rsem.csv`**: RNA-Seq V2 RSEM transcription values (used to query *SFRP4* mRNA).
* **`data/data_protein_quantification.csv`**: Proteomic quantifications (RPPA or mass-spec).
* **`data/data_mutations.csv`**: Somatic mutation profiles.
* **WSI Slides**: Raw digital pathology slides (`.svs`) downloaded directly from the GDC portal.

---

## 📂 Script Directory & Entry Points

### 1. [tnbc_sfrp4_export.py](file:///Users/shaunbenedict/Documents/TNBC/tnbc_sfrp4_export.py)
* **Purpose**: Simple export script.
* **Details**: Filters the TNBC cohort, extracts SFRP4 mRNA expression, and merges it with protein quantification values.
* **Output**: Writes the combined dataset to `output/results/tnbc_er_pr_her2_sfrp4_proteins.csv`.

### 2. [tnbc_cohort_builder.py](file:///Users/shaunbenedict/Documents/TNBC/tnbc_cohort_builder.py)
* **Purpose**: Cohort compiler and manifest generator.
* **Details**: Filters local expression, protein, and mutation datasets for TNBC patients. Queries GDC to build a slide image manifest (`tnbc_wsi_manifest.csv`) and optionally handles downloading the gigapixel slides.

### 3. [main.py](file:///Users/shaunbenedict/Documents/TNBC/main.py)
* **Purpose**: Core spatial analysis and correlation module.
* **Details**: Processes local patch folders, extracts deep learning embeddings (UNI, ResNet50), computes spatial graph entropy and tumor-stroma ratios, and computes Spearman correlation tables against sFRP4.

### 4. [tnbc_wsi_pipeline_complete.py](file:///Users/shaunbenedict/Documents/TNBC/tnbc_wsi_pipeline_complete.py)
* **Purpose**: End-to-end automated pathological and genomic pipeline.
* **Details**: Contains concurrent worker threads for querying GDC, downloading slide files, filtering/extracting patches, classifying them using TIAToolbox's PatchPredictor, performing PyRadiomics texture analysis on stroma, conducting Mann-Whitney U test comparisons, and training an XGBoost predictive classifier.

### 5. Jupyter Notebooks
* **[TNBC_sFRP4.ipynb](file:///Users/shaunbenedict/Documents/TNBC/TNBC_sFRP4.ipynb)** and **[index.ipynb](file:///Users/shaunbenedict/Documents/TNBC/index.ipynb)**: Dev playgrounds for prototyping queries, testing H&E color conversions, and checking sample sizes.

---

## 🧬 Required Patient Parameters

For a patient to be processed, the pipeline requires:
1. **Patient Identifier**: Matchable `TCGA-XX-XXXX` ID.
2. **Receptor Statuses**: Must be negative for **ER** (`ER_STATUS_BY_IHC`), **PR** (`PR_STATUS_BY_IHC`), and **HER2** (e.g. `HER2_STATUS_BY_IHC`).
3. **Molecular Profile**: Valid mRNA reading for *SFRP4* and RPPA protein values.
4. **WSI File**: A high-resolution diagnostic slide `.svs` containing viable tumor/stromal tissue.

---

## 🛠️ Setup & Dependencies

Ensure you have system-level dependencies for digital pathology libraries (like OpenSlide):
```bash
# macOS
brew install openslide
```

Install Python packages:
```bash
pip install -r requirements.txt
```
*Key libraries: `openslide-python`, `tiatoolbox` (for patch prediction), `pyradiomics` (texture extraction), `scikit-image` (morphology & Otsu masking), `xgboost` (classification), `networkx` (spatial graphs), and `pandas`/`numpy`/`scipy`.*

---

## 📈 Pipeline Output Structure

Outputs are directed into `output/` and sub-organized:
* **`output/tnbc_dataset/`**: Extracted CSV subsets (mRNA, protein, mutations) filtered strictly for TNBC.
* **`output/wsi/`**: Cached raw `.svs` diagnostic whole slide images.
* **`output/patches_2000/`**: Segmented PNG patches ($2000 \times 2000$px) organized per patient.
* **`output/results/`**:
  * `slide_manifest.csv`: Status of downloaded and processed slides.
  * `correlation_results.csv` & `feature_sfrp4_spearman.csv`: Rank correlations between spatial morphology and sFRP4.
  * `xgb_sfrp4_model.json` & `xgb_predictions.csv`: Model weights and test predictions.
  * Plots: Heatmaps (`sfrp4_group_feature_heatmap.png`), scatter plots (`sfrp4_consistency_scatter.png`), and model importance graphs (`xgb_feature_importance.png`).
