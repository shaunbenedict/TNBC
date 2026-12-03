# Phase 2: Computational Pathology & Tumor Microenvironment (TME) Spatial Feature Extraction

---

## 1. Phase Overview & Objectives

Phase 2 constitutes the **computational pathology and spatial biology engine** of the project. Leveraging the quality-controlled diagnostic Whole Slide Images (WSIs) curated in Phase 1, Phase 2 decodes the gigapixel histology of Triple-Negative Breast Cancer (TNBC) into single-cell phenotypes, spatial topology graphs, and deep foundation model representations.

### Core Objectives:
1. **Automated Tissue Masking & High-Throughput Tiling**: Segment tissue foreground from glass background using Otsu thresholding and morphological filtering via `TIAToolbox`, generating non-overlapping $512 \times 512$ patches at standardized $20\times$ magnification ($0.50\,\mu\text{m/pixel}$).
2. **Deep Instance Nuclear Segmentation & 4-Class Phenotyping**: Deploy `HoVer-Net` to predict horizontal and vertical nuclear distance gradients, disentangling hypercellular overlapping nuclei into:
   * **Neoplastic / Epithelial cells** (Malignant tumor cells)
   * **Stromal cells** (Fibroblasts / Cancer-Associated Fibroblasts [CAFs])
   * **Lymphocytes & Plasma cells** (Tumor-Infiltrating Lymphocytes [TILs])
   * **Endothelial cells** (Microvasculature)
3. **Spatial Graph Topologies & Niche Modeling**: Construct spatial cell graphs (Delaunay Triangulation, $k$-Nearest Neighbors, and radius graphs) to model local cellular microenvironments.
4. **Quantitative Spatial Biomarkers of Desmoplasia & Immune Exclusion**:
   * **Stromal-to-Tumor Ratio (STR)**
   * **Intratumoral TILs (iTILs) vs. Stromal TILs (sTILs)**
   * **TIL Exclusion Distance** (minimum distance from TILs to tumor nest borders)
   * **Peritumoral CAF Barrier Density** (fibroblast concentration along the invasive margin)
5. **Pathology Foundation Model Feature Extraction (UNI / CONCH)**: Extract 1024-dimensional visual embeddings capturing higher-order extracellular matrix (ECM) architecture, collagen organization, and cellular pleomorphism.
6. **Harmonized Slide-Level Feature Matrices**: Compile patient- and slide-level spatial metrics into standardized tabular and tensor artifacts ready for Phase 3 multimodal integration with *sFRP4* mRNA expression.

---

## 2. Biological & Spatial Pathology Rationale

### A. The Biology of Immune Exclusion in TNBC
In aggressive TNBC, clinical response to immune checkpoint inhibition (e.g., anti-PD-1 pembrolizumab) is dictated not simply by the total quantity of Tumor-Infiltrating Lymphocytes (TILs), but by their **spatial compartmentalization**:
* **Immune-Inflamed (Hot)**: TILs actively penetrate into epithelial tumor nests and engage neoplastic cells directly (**iTILs**).
* **Immune-Excluded**: High numbers of TILs are present within the tumor section, but are mechanically and biochemically trapped within the dense, fibrotic tumor stroma (**sTILs**), unable to breach the tumor boundary.
* **Immune-Desert (Cold)**: Complete paucity of lymphocytes across both stroma and tumor parenchyma.

### B. *sFRP4* and the Desmoplastic CAF Shield
Secreted Frizzled-Related Protein 4 (*sFRP4*) is a Wnt antagonist predominantly secreted by **Cancer-Associated Fibroblasts (CAFs)** undergoing myofibroblastic activation. Activated CAFs deposit dense type I collagen, fibronectin, and cross-linked extracellular matrix (ECM). 

Phase 2 is specifically designed to quantify this **physical CAF shield**:

$$
\text{Hypothesis: High } sFRP4 \iff \text{Dense Peritumoral CAF Cuffs} \iff \text{High sTIL/iTIL Ratio} \iff \text{High TIL Exclusion Distance}
$$

```mermaid
graph LR
    subgraph Stroma ["Fibrotic Stroma (sFRP4 Secretion)"]
        CAF1["Activated CAF / Myofibroblast"]
        ECM["Dense Cross-linked Collagen Matrix"]
        sTIL["Stromal TIL (sTIL) - Trapped"]
        CAF1 -->|Deposits| ECM
        ECM -->|Physically Excludes| sTIL
    end

    subgraph Margin ["Invasive Tumor Boundary"]
        Barrier["CAF Barrier Cuff (<50 um)"]
    end

    subgraph Nest ["Neoplastic Nest"]
        Tumor["TNBC Epithelial Cells"]
        iTIL["Intratumoral TIL (iTIL) - Excluded!"]
    end

    ECM --> Barrier
    Barrier -.->|Impedes Infiltration| Tumor
```

---

## 3. Mathematical Formulations of Spatial TME Metrics

Let each whole slide image contain $N$ segmented cells $\mathcal{C} = \{c_1, c_2, \dots, c_N\}$, where each cell $c_i$ is characterized by its centroid spatial coordinates $\mathbf{x}_i = (x_i, y_i) \in \mathbb{R}^2$ and its predicted phenotypic class $y_i \in \{\text{Tumor}, \text{Stroma}, \text{TIL}, \text{Endothelial}\}$.

### 1. Stromal-to-Tumor Ratio (STR)
Quantifies the global expansion of the desmoplastic compartment:

$$
\text{STR} = \frac{N_{\text{Stroma}}}{N_{\text{Tumor}} + N_{\text{Stroma}}}
$$

Where $N_{\text{Stroma}} = \sum_{i=1}^N \mathbb{I}(y_i = \text{Stroma})$ and $N_{\text{Tumor}} = \sum_{i=1}^N \mathbb{I}(y_i = \text{Tumor})$.

### 2. Intratumoral vs. Stromal TIL Compartmentalization
Let $\mathcal{T}_{\text{nests}} \subset \mathbb{R}^2$ define the spatial domain occupied by epithelial tumor nests (computed via alpha-shapes $\alpha \approx 30\,\mu\text{m}$ or convex hull clustering of tumor cell coordinates):
* **Intratumoral TILs (iTILs)**:

  $$
  \mathcal{C}_{\text{iTIL}} = \{c_i \mid y_i = \text{TIL} \land \mathbf{x}_i \in \mathcal{T}_{\text{nests}}\}
  $$

* **Stromal TILs (sTILs)**:

  $$
  \mathcal{C}_{\text{sTIL}} = \{c_i \mid y_i = \text{TIL} \land \mathbf{x}_i \notin \mathcal{T}_{\text{nests}}\}
  $$

* **Immune Exclusion Index (sTIL/iTIL Ratio)**:

  $$
  \mathcal{R}_{\text{exclusion}} = \frac{|\mathcal{C}_{\text{sTIL}}|}{|\mathcal{C}_{\text{iTIL}}| + \epsilon}
  $$

  *(A high ratio indicates severe stromal trapping / immune exclusion).*

### 3. Minimum Euclidean TIL Exclusion Distance
For each lymphocyte $c_t \in \mathcal{C}_{\text{TIL}}$, its distance to the closest neoplastic cell is:

$$
d_{\text{min}}(c_t) = \min_{c_k \in \mathcal{C}_{\text{Tumor}}} \|\mathbf{x}_t - \mathbf{x}_k\|_2
$$

The slide-level **Mean Exclusion Distance** is:

$$
\bar{D}_{\text{exclusion}} = \frac{1}{|\mathcal{C}_{\text{sTIL}}|} \sum_{c_t \in \mathcal{C}_{\text{sTIL}}} d_{\text{min}}(c_t)
$$

### 4. Peritumoral CAF Barrier Density
Defining the invasive boundary zone $\mathcal{B}_{\delta}$ as the stromal strip within distance $\delta = 50\,\mu\text{m}$ from the nearest tumor cell:

$$
\mathcal{B}_{\delta} = \{\mathbf{x} \in \mathbb{R}^2 \mid 0 < \min_{c_k \in \mathcal{C}_{\text{Tumor}}} \|\mathbf{x} - \mathbf{x}_k\|_2 \le \delta\}
$$

The **Peritumoral CAF Barrier Density** is:

$$
\rho_{\text{CAF}}^{\text{barrier}} = \frac{|\{c_i \mid y_i = \text{Stroma} \land \mathbf{x}_i \in \mathcal{B}_{\delta}\}|}{\text{Area}(\mathcal{B}_{\delta})}
$$

### 5. Spatial Graph Network Topologies
We construct a cell contact network $G = (V, E)$ where nodes $V = \mathcal{C}$:
* **Delaunay Triangulation Graph**: Connects nearest spatial neighbors without intersecting edges, mirroring physiological cell packing.
* **$k$-Nearest Neighbor Graph ($k = 8$)**: Models local signaling neighborhoods.
* **Cross-Phenotype Edge Fractions**:

  $$
  \text{Edge}_{\text{Stroma-TIL}} = \frac{|\{(u, v) \in E \mid (y_u = \text{Stroma} \land y_v = \text{TIL})\}|}{|E|}
  $$

  $$
  \text{Edge}_{\text{Tumor-TIL}} = \frac{|\{(u, v) \in E \mid (y_u = \text{Tumor} \land y_v = \text{TIL})\}|}{|E|}
  $$

  *Under an immune-excluded barrier, $\text{Edge}_{\text{Stroma-TIL}} \gg \text{Edge}_{\text{Tumor-TIL}}$.*

---

## 4. Deep Learning & Foundation Model Architecture

```mermaid
flowchart TD
    WSI[Diagnostic WSI .svs] --> MASK[TIAToolbox Tissue Masking\nOtsu + Morphological Cleaning]
    MASK --> TILING[Patch Generation\n512x512 @ 20x / 0.5 um/px]
    
    subgraph Nuclear Branch [Instance Phenotyping Branch]
        TILING --> HOVER[HoVer-Net Pretrained Backbone\nResNet-50 / FastFCN]
        HOVER --> HOVER_NP[Nuclear Pixel Branch\nDice + Cross-Entropy]
        HOVER --> HOVER_HV[Horizontal/Vertical Gradient Branch\nMSE + MSGE Loss]
        HOVER --> HOVER_NC[Nuclear Classification Branch\n4 Classes: Tumor, Stroma, TIL, Endo]
        HOVER_NP & HOVER_HV & HOVER_NC --> WATERSHED[Energy Landscape Marker Watershed\nPixel-Perfect Nuclear Instances]
        WATERSHED --> CELL_COORDS[Centroids x,y & Cell Types]
        CELL_COORDS --> GRAPH[Spatial Graph Engine\nDelaunay + k-NN + Exclusion Metrics]
    end

    subgraph Foundation Branch [Deep Feature Embedding Branch]
        TILING --> FOUNDATION[Pathology Foundation ViT\nUNI / CONCH / ViT-L-16]
        FOUNDATION --> EMBEDDINGS[1024-D Architectural & ECM Embeddings]
    end

    GRAPH --> MASTER_SPATIAL[Slide-Level Spatial Metrics CSV]
    EMBEDDINGS --> H5_FEATS[Patch Embeddings .h5 / .pt]
```

### Why HoVer-Net Over Bounding Box Detectors (e.g., YOLO)?
1. **Extreme Nuclear Clumping in High-Grade TNBC**: TNBC is characterized by high mitotic activity, pleomorphic giant nuclei, and multinucleated clusters. Bounding boxes overlap heavily and fail non-maximum suppression (NMS).
2. **Gradient-Guided Distance Energy**: HoVer-Net maps horizontal and vertical distance vectors normalized to $[-1, +1]$ relative to the center of mass of each nucleus. Inverting gradients creates a sharp energy valley at cell-cell contacts, allowing marker-controlled watershed segmentation to split tightly touching nuclei without touching error.
3. **Simultaneous Segmentation and Classification**: Avoids a clumsy two-stage pipeline by classifying each instance at the point of gradient convergence.

---

## 5. Technical Implementation Details & Execution Plan

### Step-by-Step Script Pipeline:
* **Script**: `src/phase2_wsi_processor.py`
* **Input**: 
  * `output/phase1_cohort/tcga_tnbc_cohort_master.csv` (109 patients with valid WSIs)
  * `data/wsi/*.svs` (Raw whole-slide images)
* **Execution Flow**:
  1. Filter cohort for slides that passed Phase 1 QC (prioritizing the 70 Diagnostic FFPE resections).
  2. Instantiate `tiatoolbox.models.architecture.hovernet.HoVerNet` or inference engine with model weights pretrained on `CoNSeP` / `PanNuke`.
  3. Extract cellular coordinates, compute Delaunay triangulation and distance exclusion metrics per slide.
  4. Extract 1024-D feature representations for all tissue patches using ViT foundation models.
  5. Save master spatial pathology summary to `output/phase2_features/`.

### Directory & Output File Schema:
```text
output/phase2_features/
├── cell_detections/               # Single-cell tables per slide (x, y, type, confidence)
│   ├── TCGA-A2-A0T0-01Z-00-DX1.parquet
│   └── ...
├── patch_embeddings/              # 1024-D UNI / CONCH foundation embeddings
│   ├── TCGA-A2-A0T0-01Z-00-DX1.h5
│   └── ...
├── slide_spatial_metrics.csv      # Aggregated slide-level metrics (STR, sTIL/iTIL, exclusion dist)
└── phase2_execution_summary.json  # Runtime, tile counts, and cell counts audit
```

---

## 6. Phase 2 Defense Q&A: What Your Committee Will Ask

### Q1: "Why did you process images at $20\times$ ($0.5\,\mu\text{m/pixel}$) rather than native $40\times$ ($0.25\,\mu\text{m/pixel}$)?"
> **Your Answer**: *"In computational pathology, $20\times$ magnification ($0.50\,\mu\text{m/pixel}$) represents the standard sweet spot established in the literature (e.g., HoVer-Net, PanNuke, and CoNSeP benchmarks). At $0.50\,\mu\text{m/pixel}$, nuclear chromatin patterns and boundaries are fully distinguishable for precise segmentation, while reducing the computational pixel footprint by $4\times$ compared to $40\times$. Processing full gigapixel slides at $40\times$ provides negligible gains in nuclear classification accuracy while quadrupling memory consumption and inference latency."*

### Q2: "How did you prevent glass background, tissue folds, and coverslip bubbles from confounding your spatial metrics?"
> **Your Answer**: *"In Phase 2, we implement an automated two-stage filtering workflow via TIAToolbox: first, Otsu thresholding coupled with morphological opening and closing generates a high-confidence tissue foreground mask, rejecting transparent glass. Second, during patch extraction, each $512 \times 512$ tile must satisfy a minimum tissue cellularity threshold ($\ge 50\%$ tissue area). Patches dominated by coverslip edges, blur, or glass are discarded before entering HoVer-Net inference."*

### Q3: "What is the clinical and biological distinction between Stromal TILs (sTILs) and Intratumoral TILs (iTILs)?"
> **Your Answer**: *"According to the International Immuno-Oncology Biomarker Working Group guidelines, Stromal TILs (sTILs) are lymphocytes dispersed in the fibrous stroma that do not have direct physical contact with carcinoma cells, whereas Intratumoral TILs (iTILs) have infiltrated directly into neoplastic cell nests. In TNBC, a high sTIL-to-iTIL ratio is the classic hallmark of immune exclusion: the immune system has successfully mounted a lymphocytic response and homed to the tumor site, but an activated, desmoplastic CAF barrier prevents physical tumor engagement."*

### Q4: "How does Phase 2 connect directly to your central hypothesis regarding sFRP4?"
> **Your Answer**: *"sFRP4 is hypothesized to be a driver and molecular marker of myofibroblastic CAF activation. In Phase 2, we directly quantify the physical consequences of that activation: the Stromal-to-Tumor Ratio, the density of fibroblasts at the tumor margin (CAF barrier density), and the distance TILs are held away from tumor nests (exclusion distance). These quantitative spatial metrics are the exact independent variables passed into Phase 3 to correlate with continuous sFRP4 mRNA expression."*
