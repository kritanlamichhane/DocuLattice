# DocuLattice — Mathematical & Algorithmic Architecture

[![Framework](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Document_AI-Layout_%26_Table_Parsing-blue.svg)](#)
[![Hardware](https://img.shields.io/badge/Target_GPU-RTX_3050_6GB_FP16-76B900.svg)](#)

**DocuLattice** formulates document understanding as a structured mapping from an unstructured 2D visual tensor $I \in \mathbb{R}^{H \times W \times 3}$ to an ordered, hierarchical Document Object Model (DOM) tree $\mathcal{T}$:

$$f_{\text{DocuLattice}} : \mathbb{R}^{H \times W \times 3} \longrightarrow \mathcal{T} = \big( V, E, \Sigma \big)$$

where $V$ denotes ordered semantic layout nodes, $E$ represents spatial containment edges (such as table-to-cell hierarchy), and $\Sigma$ represents decoded textual, tabular, and mathematical payloads.

---

## Pipeline Overview

| Stage | Module | Mathematical Formulation | Output Representation |
| :--- | :--- | :--- | :--- |
| **Stage 0** | `src/layout/pdf_loader.py` | Affine typographic scaling ($M \in \mathbb{R}^{2 \times 2}$) | Normalized tensor $I \in \mathbb{R}^{H \times W \times 3}$ |
| **Stage 1** | `src/layout/detector.py` | Multi-scale feature pyramid + CIoU + NMS | Unordered box set $B = \{b_1, \dots, b_N\}$ |
| **Stage 2** | `src/reading_order/xy_cut.py` | 1D projection profile valley partitioning | Ordered permutation $\pi(B)$ |
| **Stage 3** | `src/tables/table_parser.py` | CTC decoding + Bipartite Area-Overlap assignment | HTML DOM trees, LaTeX, & text strings |
| **Stage 4** | `api/` & `tests/` | Unit-square normalization + Tree-Edit Distance | Resolution-independent JSON & TEDS score |

---

## Stage 0: Rasterization & Spatial Normalization

Vector PDF primitives are defined in continuous typographic points ($\frac{1}{72}\text{ in}$). To preserve sub-pixel structural features (such as $1\text{ pt}$ cell borders and mathematical subscripts) prior to convolutional downsampling, Stage 0 applies a uniform affine scaling transformation:

$$\begin{bmatrix} x_{\text{px}} \\ y_{\text{px}} \end{bmatrix} = \begin{bmatrix} s & 0 \\ 0 & s \end{bmatrix} \begin{bmatrix} x_{\text{pt}} \\ y_{\text{pt}} \end{bmatrix}, \quad s = \frac{\text{DPI}}{72}$$

At $\text{DPI} = 200$, $s \approx 2.78$, guaranteeing that thin $1\text{ pt}$ ruling lines span $\ge 2\text{–}3$ pixels without aliasing while bounding memory footprint before resizing to $1280 \times 1280$ for backbone inference.

---

## Stage 1: Layout Region Localization

Given an input page image $I$, the detector predicts a set of $N$ semantic blocks:

$$B = \big\{ b_i = (x_{1,i}, y_{1,i}, x_{2,i}, y_{2,i}, c_i, p_i) \big\}_{i=1}^{N}$$

where $c_i \in \mathcal{C}_{\text{DocLayNet}}$ (11 classes: `Title`, `Text`, `Table`, `Figure`, `Formula`, `Caption`, `Footnote`, `List-item`, `Page-header`, `Page-footer`, `Section-header`) and $p_i \in [0, 1]$ is the class confidence.

### Bounding-Box Regression Objective
Box coordinates are optimized via **Complete Intersection over Union (CIoU)** loss, jointly penalizing overlap area, normalized Euclidean center distance $\rho^2(\mathbf{b}, \mathbf{b}^{gt})$, and aspect-ratio divergence $v$:

$$\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU}(b, b^{gt}) + \frac{\rho^2(\mathbf{b}, \mathbf{b}^{gt})}{d^2} + \alpha v$$

where $d$ is the diagonal length of the smallest enclosing box covering $b$ and $b^{gt}$, and:

$$v = \frac{4}{\pi^2} \left( \arctan \frac{w^{gt}}{h^{gt}} - \arctan \frac{w}{h} \right)^2, \quad \alpha = \frac{v}{(1 - \text{IoU}) + v}$$

Redundant overlapping predictions are suppressed via class-aware **Non-Maximum Suppression (NMS)** with threshold $\tau_{\text{nms}}$.

---

## Stage 2: Reading Order Reconstruction (Recursive XY-Cut)

Standard left-to-right sorting fails on multi-column layouts because horizontal lines interleave across column gutters. Stage 2 recovers a human reading permutation $\pi$ by constructing a hierarchical **XY-Tree** via 1D occupancy projections.

For any subset of blocks $S \subseteq B$, we define vertical and horizontal projection profiles:

$$P_Y(y) = \sum_{b_i \in S} \mathbb{I}(y_{1,i} \le y \le y_{2,i}), \quad P_X(x) = \sum_{b_i \in S} \mathbb{I}(x_{1,i} \le x \le x_{2,i})$$

1. **Horizontal Partitioning (Y-Cut):** Identify contiguous intervals $[y_a, y_b]$ where $P_Y(y) = 0$ and $y_b - y_a > \delta_y$. Split $S$ into top-to-bottom bands $S_1, S_2, \dots, S_k$.
2. **Vertical Partitioning (X-Cut):** Within any indivisible horizontal band, identify contiguous column gutters $[x_a, x_b]$ where $P_X(x) = 0$ and $x_b - x_a > \delta_x$. Split into left-to-right columns.
3. **Pre-Order Traversal:** Recursively apply Steps 1–2 until no valid whitespace valley exists, then sort leaf clusters lexicographically by $(y_1, x_1)$. A depth-first pre-order traversal yields the linear reading sequence $\pi(B)$.

---

## Stage 3: Multi-Modal Content & Table Structure Parsing

Each ordered block $b_{\pi(k)}$ is routed to a specialized decoder conditioned on its semantic class $c_k$:

### 1. Text & Header Recognition (CTC Decoding)
Cropped text lines are encoded into temporal feature sequences $X = (x_1, \dots, x_T)$ and trained under **Connectionist Temporal Classification (CTC)** loss, marginalizing over all valid monotonic alignments $\mathcal{A}(Y)$ containing blank tokens $\epsilon$:

$$P(Y \mid X) = \sum_{A \in \mathcal{A}(Y)} \prod_{t=1}^{T} p(a_t \mid X)$$

### 2. Table Structure & Spanning-Cell Reconstruction
Tables with merged headers (`rowspan`, `colspan`) are parsed by decoupling structural detection from token recognition:
* **Structure Decoder (Table Transformer):** Predicts structural bounding boxes $S = \{s_1, \dots, s_M\}$ corresponding to `table row`, `table column`, and `table spanning cell`.
* **Token Detector (OCR):** Extracts word bounding boxes $W = \{w_1, \dots, w_K\}$ with recognized strings.
* **Geometric Bipartite Assignment:** Each word token $w_j$ is assigned to structural cell $s_i^*$ by maximizing **Intersection over Word Area** (rather than standard IoU, which penalizes small words inside large spanning cells):

$$s_i^* = \arg\max_{s_i \in S} \frac{\text{Area}(w_j \cap s_i)}{\text{Area}(w_j)} \quad \text{subject to} \quad \frac{\text{Area}(w_j \cap s_i)}{\text{Area}(w_j)} > \tau_{\text{cell}}$$

Grid intersections $(r, c)$ are then compiled into a valid HTML `<table>` DOM tree preserving `rowspan` and `colspan` attributes.

### 3. Mathematical Formula Decoding
Blocks classified as `Formula` are encoded via a Vision Transformer patch embedding $Z_0$ and decoded auto-regressively into LaTeX token sequences $y = (y_1, \dots, y_L)$:

$$\mathcal{L}_{\text{LaTeX}} = -\sum_{t=1}^{L} \log P(y_t \mid y_{<t}, Z_{\text{enc}})$$

---

## Stage 4: Schema Serialization & Quantitative Evaluation

### Resolution-Independent Coordinate Normalization
All exported bounding boxes are mapped onto the unit square $[0, 1]^2$ so downstream frontends render overlays independently of viewport DPI:

$$\hat{x}_1 = \frac{x_1}{W}, \quad \hat{y}_1 = \frac{y_1}{H}, \quad \hat{x}_2 = \frac{x_2}{W}, \quad \hat{y}_2 = \frac{y_2}{H}$$

### Evaluation Metrics
* **Layout Localization:** Mean Average Precision across IoU thresholds $[0.50 : 0.05 : 0.95]$ ($\text{mAP}_{50:95}$).
* **Table Reconstruction Fidelity:** Evaluated via **Tree-Edit-Distance-based Similarity (TEDS)** between the predicted HTML DOM tree $T_a$ and ground-truth DOM tree $T_b$:

$$\text{TEDS}(T_a, T_b) = 1 - \frac{\text{EditDist}(T_a, T_b)}{\max\big(|T_a|, |T_b|\big)}$$

where $|T|$ is the node cardinality of tree $T$ and $\text{EditDist}$ is the minimum cost of node insertions, deletions, and tag/content substitutions.

---

## Hardware & Memory Constraints (RTX 3050 — 6 GB VRAM)

To execute multi-stage vision pipelines within a $6\text{ GB}$ VRAM ceiling without Out-Of-Memory (OOM) faults:
1. **Half-Precision Execution (`FP16`):** Model weights and activations run in IEEE 754 `float16`, halving activation tensor memory footprint.
2. **Sequential Stage Lifecycle:** Stage 1 (Layout YOLO) and Stage 3 (Table Transformer) execute sequentially with explicit cache clearing (`torch.cuda.empty_cache()`), keeping peak VRAM usage below $3.2\text{ GB}$.