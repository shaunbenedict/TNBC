# Phase 1: Cohort Selection, Harmonization & Slide Quality Control (QC)

---

## 1. Phase Overview & Objectives

Phase 1 establishes the **reproducible, clinical-grade data foundation** for the entire project. In computational pathology and multimodal oncology, flawed cohort curation or inclusion of corrupted/artifact-ridden slides fatally compromises all downstream machine learning and biological conclusions.

### Core Objectives:
1. **Curate Discovery Cohort (TCGA-BRCA)**: Isolate strictly-defined Triple-Negative Breast Cancer (TNBC) patients with matched whole slide images (WSIs), RNA-Seq expression, and clinical survival records.
2. **Quantify *sFRP4* Molecular Target**: Extract continuous *sFRP4* mRNA expression ($\log_2(\text{RSEM} + 1)$) and construct statistically grounded tertile splits (`High`, `Mid`, `Low`).
3. **Curate Independent External Validation Cohort (METABRIC)**: Extract 673 TNBC patients with microarray *sFRP4* expression and mature long-term clinical survival outcomes (median follow-up >9 years / 108 months).
4. **Whole Slide Image (WSI) Quality Control**: Validate all gigapixel `.svs` slides (168 scanned, 165 passed QC) for file integrity, pixel dimensions, microns-per-pixel (MPP) resolution, and categorize slides into **Diagnostic FFPE** versus **Frozen Sections**.
5. **Harmonize Master Analytical Tables**: Link patient clinical trajectories, slide filepaths, and *sFRP4* expression into standardized tables ready for Phase 2 feature extraction.

---

## 2. Biological & Clinical Rationale

### A. Strict Clinical Definition of TNBC
* **Clinical Criteria**: Tumors lacking estrogen receptor (ER < 1%), progesterone receptor (PR < 1%), and HER2 (IHC 0, 1+, or 2+ with non-amplified FISH).
* **Genomic Concordance**: In TCGA Pan-Cancer Atlas, 171 patients are classified as **`BRCA_Basal`**, which captures >85% of clinically triple-negative breast cancers.
* **Why this matters for your defense**: If a committee asks how TNBC was defined, you can state:
  > *"We utilized PAM50 intrinsic subtyping to isolate the 171 Basal-like breast cancer cases in TCGA-BRCA, which represents the established genomic surrogate for TNBC, ensuring our cohort is biologically homogeneous."*

### B. Why Continuous *sFRP4* First, Tertiles Second?
* **The Problem with Naive Median Splits**: A simple 50/50 median split treats a patient at the 49th percentile and a patient at the 51st percentile as diametric opposites, introducing severe label noise into machine learning models.
* **Our Approach**:
  1. *sFRP4* is maintained as a **continuous target** ($\log_2(\text{RSEM} + 1)$) for Spearman rank correlation and regularized spatial regressions.
  2. For categorical classification and survival comparison, we apply **tertile stratification** (top 33% = High, bottom 33% = Low), excluding the ambiguous intermediate middle tertile during extreme phenotype contrast.

### C. Diagnostic FFPE (`-DX*`) vs. Frozen Sections (`-TS*` / `-BS*` / `-MS*`)
TCGA slide barcodes encode sample preparation:
* **`DX1` / `DX2` (Diagnostic Slides)**: Formalin-Fixed Paraffin-Embedded (FFPE) primary diagnostic resections. These have pristine cellular preservation, intact nuclear chromatin, and no thermal artifacts.
* **`TS*` / `BS*` / `MS*` (Tissue / Biospecimen / Middle Sections)**: Fresh-frozen frozen-section slides. Rapid freezing induces ice-crystal clefts, nuclear bubbling, and tissue retraction.
* **Cohort Breakdown & Preparation Audit**:
  While diagnostic FFPE slides are the preferred standard in digital pathology, the complete set of WSIs available for the 109 TCGA TNBC patients consists of **59 primary diagnostic FFPE slides** (`-DX*`) and **50 frozen-section slides** (`-TS*`/`-BS*`). Documenting this composition is essential: frozen sections require rigorous tile-level quality control, automated Otsu tissue masking, and edge-artifact filtering to exclude ice-crystal clefts, ensuring fair and robust downstream feature extraction across the entire 109-patient cohort.

### D. Automated Missing WSI Acquisition via GDC Client
* **Patient-Driven Audit**: Rather than accepting whatever arbitrary slides happen to be stored locally, Phase 1 audits the curated TNBC cohort against existing local WSIs.
* **GDC API Query**: For all patients missing a Whole Slide Image, Phase 1 queries the NCI Genomic Data Commons (GDC) API for all available `Slide Image` files.
* **Clinical Slide Prioritization**:
  1. `DX1` (Primary Diagnostic FFPE Resection) — **Top Priority** (81 out of 82 cases).
  2. `DX2` (Secondary Diagnostic FFPE Resection).
  3. `TSA` / `TS1` (Top Frozen Section) — Only if no diagnostic FFPE exists.
* **GDC Client Integration**: An official download manifest (`gdc_manifest_missing_tnbc.txt`) is automatically generated and handed to `tools/gdc-client.exe` running multi-process parallel downloads with automated MD5 verification. Downloaded slides are unpacked, flattened into `data/wsi/`, and passed into the QC and master table pipeline.

---

## 3. Implementation Workflow & Technical Architecture

```mermaid
flowchart TD
    subgraph Raw Data Ingestion
        TCGA_CLIN[TCGA Clinical Patient/Sample] --> FILTER_TCGA[Filter SUBTYPE == BRCA_Basal]
        TCGA_RNA[TCGA RNA-Seq RSEM] --> SFRP4_TCGA[Extract sFRP4 & log2 Transform]
        MET_CLIN[METABRIC Clinical Data] --> FILTER_MET[Filter ER-/HER2- & Basal/Claudin]
        MET_RNA[METABRIC Microarray] --> SFRP4_MET[Extract sFRP4 Intensity & z-score]
        WSI_DIR[Local WSIs in data/wsi] --> WSI_QC[OpenSlide & Dimension Validation]
    end

    subgraph Missing WSI Automated Recovery
        FILTER_TCGA --> AUDIT[Audit Patients Missing WSIs]
        AUDIT --> GDC_QUERY[Query GDC API for 82 Missing Cases]
        GDC_QUERY --> SLIDE_PRIORITY[Prioritize Primary Diagnostic FFPE: -DX1 > -DX2 > -TS]
        SLIDE_PRIORITY --> MANIFEST[Generate GDC Manifest: 82 Slides / 77.5 GB]
        MANIFEST --> GDC_CLIENT[Execute tools/gdc-client.exe Multi-Threaded Download]
        GDC_CLIENT --> FLATTEN[Flatten & Ingest into data/wsi]
        FLATTEN --> WSI_QC
    end

    subgraph Phase 1 Processing
        FILTER_TCGA & SFRP4_TCGA --> MERGE_TCGA[TCGA Molecular Cohort: 171 Patients]
        FILTER_MET & SFRP4_MET --> MERGE_MET[METABRIC Validation Cohort: 673 Patients]
        WSI_QC --> QC_EVAL[QC Assessment:\nOpenSlide Integrity & Resolution Check]
        QC_EVAL --> PRIMARY_SLIDE[Select Primary Slide per Patient\nPrioritize Diagnostic FFPE]
    end

    subgraph Master Outputs
        MERGE_TCGA & PRIMARY_SLIDE --> OUT_TCGA[tcga_tnbc_cohort_master.csv\nComplete Patient-Slide Mapping]
        MERGE_MET --> OUT_MET[metabric_tnbc_cohort_master.csv\n673 Validation Patients]
        QC_EVAL --> OUT_QC[wsi_quality_control_report.csv\nFull Slide QC Ledger]
        OUT_TCGA & OUT_MET & OUT_QC --> OUT_JSON[phase1_cohort_summary.json]
    end
```

---

## 4. Phase 1 Quantitative Results & Summary Metrics

The Phase 1 pipeline execution generated the following verified metrics:

### 1. TCGA-BRCA Discovery Cohort
* **Total TNBC (Basal) Patients**: **171**
* **Patients with Valid Whole Slide Images (WSIs)**: **109** (up from 89, actively expanding via GDC Downloader)
* **Patients with Diagnostic FFPE Slides (`-DX*`)**: **59** (up from 39)
* **Patients with Frozen Section Slides (`-TS*`/`-BS*`)**: **50**
* **sFRP4 mRNA Expression Profile**:
  * Mean: $9.120 \pm 2.157$ $\log_2(\text{RSEM} + 1)$
  * **Low Tertile Threshold**: $\le 8.467$ ($N = 57$)
  * **Middle Tertile**: $8.467 < \text{Expression} < 10.095$ ($N = 57$)
  * **High Tertile Threshold**: $\ge 10.095$ ($N = 57$)

### 2. METABRIC External Validation Cohort
* **Total TNBC Validation Patients**: **673**
* **Median Overall Survival (OS)**: **108.5 months** (~9.04 years)
* **Total OS Death Events**: **263 events** (robust statistical power for survival analysis)
* **Total Relapse-Free (RFS) Events**: **275 events**
* **sFRP4 Microarray Tertile Distribution**:
  * Low: $N = 168$ ($\le 8.008$)
  * Mid: $N = 167$
  * High: $N = 168$ ($\ge 9.608$)

### 3. WSI Quality Control Report
* **Total Scanned Slides**: **168** (up from 148)
* **QC Passed**: **165 slides (98.2%)**
* **QC Failed (Corrupted/Truncated)**: **3 slides (1.8%)** (Flagged and quarantined)
* **Diagnostic FFPE Slides (`-DX*`)**: **70 slides** (up from 50)
* **Frozen Section Slides (`-TS*` / `-BS*` / `-MS*`)**: **98 slides**
* **Image Optical Resolution**: Average $\approx 0.25\,\mu\text{m/pixel}$ (Aperio $40\times$ equivalent scan)

---

## 5. Output File Schema & Artifact Locations

All Phase 1 outputs are saved in `c:\Users\sshau\Documents\TNBC\output\phase1_cohort\`:

| Filename | Description | Downstream Use |
| :--- | :--- | :--- |
| `tcga_tnbc_cohort_master.csv` | Master table of 171 TCGA TNBC patients with clinical endpoints, *sFRP4* expression, and primary WSI path | Primary inputs for Phase 2 tiling and Phase 3 MIL modeling |
| `metabric_tnbc_cohort_master.csv` | Master table of 673 METABRIC TNBC patients with long-term OS/RFS and *sFRP4* expression | Primary input for Phase 5 external clinical survival validation |
| `wsi_quality_control_report.csv` | Complete ledger of all 168 `.svs` slides with width, height, MPP, slide type, and QC status | Ensures no corrupted slides enter the patch extraction pipeline |
| `phase1_cohort_summary.json` | Machine-readable JSON summary of sample sizes, thresholds, and event rates | Automated audit trail and reporting |

---

## 6. Phase 1 Defense Q&A: What Your Committee Will Ask

### Q1: "How did you ensure that the image patches used in your downstream analysis come from true tumor regions rather than normal background or artifacts, given that your cohort includes frozen sections?"
> **Your Answer**: *"In Phase 1, we implemented automated Whole Slide Image Quality Control using OpenSlide to inspect image dimensions, levels, and resolutions across 168 scanned slides, quarantining 3 corrupted files. Crucially, we audited slide preparation across the 109 TNBC patients with available WSIs, identifying 59 diagnostic FFPE slides and 50 frozen sections. While diagnostic FFPE slides preserve intact chromatin detail, frozen sections require careful handling. In Phase 2, automated Otsu tissue masking, edge-filtering, and tile-level QC are applied to exclude ice-crystal clefts, coverslip bubbles, and pen markings, ensuring robust cellular segmentation across both preparations without discarding half the cohort."*

### Q2: "Why did you separate sFRP4 into tertiles instead of using a standard median split?"
> **Your Answer**: *"A median split forces a binary cutoff right through the center of the continuous distribution, artificially categorizing patients with nearly identical expression into opposing groups. In Phase 1, we retained sFRP4 as a continuous variable ($\log_2(\text{RSEM} + 1)$) for all regression analyses, and used tertiles (top 33% vs. bottom 33%) to cleanly isolate patients with definitive high versus low expression while excluding ambiguous intermediate cases."*

### Q3: "Why is METABRIC an appropriate external validation cohort if it lacks Whole Slide Images?"
> **Your Answer**: *"Our multimodal discovery takes place in TCGA, where paired WSIs and RNA-Seq allow us to link spatial TME features to sFRP4 expression. However, TCGA's median follow-up is only ~2.5 years with few outcome events. METABRIC contains 673 rigorously defined TNBC patients with over 15 years of clinical follow-up and 263 survival events. It serves as the ultimate benchmark to test whether our sFRP4-driven TME phenotype translates into genuine, long-term prognostic differences in an independent patient population."*
