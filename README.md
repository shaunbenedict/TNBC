# 🧬 TNBC Multi-Modal WSI Pipeline

Welcome to the **Triple-Negative Breast Cancer (TNBC) Multi-Modal Whole Slide Image (WSI) Pipeline**. This project is an end-to-end bioinformatics and machine learning framework designed to integrate clinical records, genomics (mutations), transcriptomics (RNA-seq), proteomics (protein expression), and histology (Whole Slide Image patch features and spatial graphs) for clinical cohorts—with a focus on predicting molecular targets like `SFRP4`.

---

## 🗺️ Pipeline Architecture

The pipeline is split into modular phases that can be executed independently or orchestrated as a single run:

```mermaid
flowchart TD
    %% Dataset Loading & DB
    subgraph DataLoading [Phase 1: Loading & Standardization]
        TCGA[TCGA-BRCA Loader] --> Standardize[Standardized Database Manager]
        CPTAC[CPTAC-Breast Loader] --> Standardize
        Standardize --> DB[(SQLite DB + Compressed CSVs)]
    end

    %% Cohort & Molecular
    subgraph Cohort [Phases 2 & 3: Cohort Selection]
        DB --> Query[Select TNBC Cohort ER-/PR-/HER2-]
        Query --> Extract[Extract Clinical, Mutation, RNA, Protein Data]
    end

    %% WSI Download & QC
    subgraph WSI [Phases 4 & 5: WSI Download & QC]
        Extract --> GDC[GDC Slide Downloader]
        GDC --> Slides[WSI Slides .svs]
        Slides --> QC[Tiling & QC Tissue detection / Blur check]
        QC --> Patches[QC-Passed Patches 512x512]
    end

    %% Features & Modeling
    subgraph FeatureGen [Phases 8 & 10: Feature Generation]
        Patches --> UNI[MahmoodLab/UNI Feature Extraction]
        UNI --> Embeddings[Patch Embeddings 1024-D]
        
        Patches --> Histology[Tumor/Stroma HED Segmentation & Graph Modeling]
        Histology --> GraphFeatures[Topological & Morphological Features]
    end

    %% MIL & Fusion
    subgraph FusionMIL [Phases 9 & 11: Classification & Fusion]
        Embeddings --> MIL[Gated Attention MIL Classifier]
        
        Extract & Embeddings & GraphFeatures --> Fusion[Phase 11: Multi-Modal Feature Fusion]
        Fusion --> FinalCSV[(patient_features.csv)]
    end
```

---

## 📂 Repository Structure

The layout of the codebase is structured as follows:

*   **`src/`**: Primary pipeline source code.
    *   **[src/loader/](file:///c:/Users/sshau/Documents/TNBC/src/loader)**: Handles raw dataset loading and local SQL database warehousing.
        *   [base.py](file:///c:/Users/sshau/Documents/TNBC/src/loader/base.py): Base class defining the dataset loader interface.
        *   [tcga.py](file:///c:/Users/sshau/Documents/TNBC/src/loader/tcga.py): Fetches TCGA clinical, mutation, and WSI metadata via cBioPortal and GDC APIs.
        *   [cptac.py](file:///c:/Users/sshau/Documents/TNBC/src/loader/cptac.py): Pulls and standardizes clinical, mutation, proteomic, and transcriptomic matrices for CPTAC-Breast.
        *   [database.py](file:///c:/Users/sshau/Documents/TNBC/src/loader/database.py): Manages saving data to SQLite (`patient_database.db`) and compressed expression matrices (`.csv.gz`).
    *   [cohort_molecular_extraction.py](file:///c:/Users/sshau/Documents/TNBC/src/cohort_molecular_extraction.py): Selects the TNBC subset (ER-/PR-/HER2-) and extracts patient-specific molecular profiles.
    *   [wsi_download_qc.py](file:///c:/Users/sshau/Documents/TNBC/src/wsi_download_qc.py): Downloads high-resolution WSI `.svs` slides using concurrent chunked Range requests, performs background subtraction, runs Laplacian blur filtering, and extracts tissue patches.
    *   [uni_feature_extraction.py](file:///c:/Users/sshau/Documents/TNBC/src/uni_feature_extraction.py): Runs patches through Mahmood Lab's `UNI` pathology foundation model (or a fallback ViT) to extract 1024-D feature representations.
    *   [attention_mil.py](file:///c:/Users/sshau/Documents/TNBC/src/attention_mil.py): Implements a gated Attention-based Multiple Instance Learning (Attention MIL) network in PyTorch to classify patient slides.
    *   [histology_features.py](file:///c:/Users/sshau/Documents/TNBC/src/histology_features.py): Segments tiles into tumor/stroma using HED color space, extracts morphological features, builds spatial KNN tile graphs, and extracts topological metrics (e.g. clustering coefficient, path length).
    *   [feature_fusion.py](file:///c:/Users/sshau/Documents/TNBC/src/feature_fusion.py): Fuses clinical, RNA-seq, proteomic, mutation status, graph-based histology features, and bag-level WSI embeddings into a single consolidated matrix.
    *   [run_pipeline.py](file:///c:/Users/sshau/Documents/TNBC/src/run_pipeline.py): The main command-line entry point orchestrating all pipeline phases.
*   **`tests/`**: Suite of automated tests.
    *   [generate_mock_data.py](file:///c:/Users/sshau/Documents/TNBC/tests/generate_mock_data.py): Synthesizes mock clinical and molecular tables, and generates small dummy images to test the pipeline end-to-end locally.
    *   [test_cohort_molecular_extraction.py](file:///c:/Users/sshau/Documents/TNBC/tests/test_cohort_molecular_extraction.py): Validates TNBC cohort query and SQL extraction.
    *   [test_features_mil.py](file:///c:/Users/sshau/Documents/TNBC/tests/test_features_mil.py): Validates Attention MIL forward pass, feature extraction logic, and multi-modal feature fusion.
    *   [test_wsi_download_qc.py](file:///c:/Users/sshau/Documents/TNBC/tests/test_wsi_download_qc.py): Validates WSI chunk downloading, thumbnail extraction, tissue segmentation, and tiling.
*   **`requirements.txt`**: Project dependency definitions.
*   **`.gitignore`**: Defines ignored patterns (e.g. local data directories, output slides, large test files, `.DS_Store`).

---

## ⚙️ Setup and Installation

### Prerequisites
1.  **OpenSlide**: Whole slide processing relies on the native `OpenSlide` C library.
    *   **Windows**: Download binaries from [OpenSlide Windows Binaries](https://openslide.org/download/) and add them to your system PATH.
    *   **macOS / Linux**: Install via package managers (e.g. `brew install openslide` or `sudo apt-get install openslide-tools`).
2.  **Environment Variables**: Create a `.env` file in the root folder. If you plan to run feature extraction with the `MahmoodLab/UNI` model, provide a Hugging Face Hub token with access privileges:
    ```env
    HF_TOKEN=your_huggingface_token_here
    ```

### Installation
Clone this repository and install python packages:
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

### 1. Generate Mock Data (For local dry runs & testing)
Before running the pipeline on massive clinical cohorts, generate synthetic dummy data in the `mock_data` and `mock_output` directories:
```bash
python tests/generate_mock_data.py
```

### 2. Run the Pipeline Orchestration
The main CLI tool is [src/run_pipeline.py](file:///c:/Users/sshau/Documents/TNBC/src/run_pipeline.py). It offers granular control over which phases run.

| Command Option | Phase Description |
| :--- | :--- |
| `--run-loader` | Run Phase 1: Load and standardize TCGA-BRCA and CPTAC datasets into SQLite DB. |
| `--run-feature-extraction` | Run Phase 8: Run deep feature extraction (UNI embeddings) on patches. |
| `--run-attention-mil` | Run Phase 9: Train Gated Attention MIL model using extracted embeddings. |
| `--run-histology-features` | Run Phase 10: Extract hand-crafted morphology & graph-topology histology features. |
| `--run-feature-fusion` | Run Phase 11: Fuse clinical, mutation, RNA, protein, histology, and MIL embeddings. |

#### Complete Run (Using Mock Data)
```bash
python src/run_pipeline.py --data-dir mock_data --output-dir mock_output/standardized_db --patches-dir mock_output/patches_512 --features-dir mock_output/features --cohort-dir mock_output/cohort_extraction --mock-embeddings --run-loader --run-feature-extraction --run-attention-mil --run-histology-features --run-feature-fusion
```

### 3. Run Individual Pipeline Phases

*   **Cohort Selection and Molecular Extraction**:
    ```bash
    python src/cohort_molecular_extraction.py --db-dir output/standardized_db --output-dir output/cohort_extraction
    ```
*   **WSI Downloader & QC/Tiling Pipeline**:
    ```bash
    python src/wsi_download_qc.py --db-dir output/standardized_db --cohort-dir output/cohort_extraction --slides-dir output/wsi --patches-dir output/patches_512
    ```
*   **Histology Morphological & Graph Features**:
    ```bash
    python src/histology_features.py --patches-dir output/patches_512 --features-dir output/features
    ```
*   **Feature Fusion**:
    ```bash
    python src/feature_fusion.py --db-dir output/standardized_db --features-dir output/features --output-dir output/features
    ```

---

## 🧪 Testing Suite

Automated unit and integration tests are located in the `tests/` directory.

To run all tests:
```bash
pytest
```
To run a specific test suite:
```bash
pytest tests/test_features_mil.py
```

> [!IMPORTANT]
> The test suite is designed to run automatically against synthesized mock datasets generated by `generate_mock_data.py`. No API calls or heavy slide downloads are performed during testing.
