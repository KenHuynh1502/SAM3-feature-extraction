# Interactive SAM Feature Extractor

An interactive tool built with Python, OpenCV, and Ultralytics SAM (Segment Anything Model) for segmenting microscope images, extracting multi-dimensional particle morphology and surface texture features, and saving structured assets.

---

## Features

* **Interactive Point Labeling:** Click on wear particles in microscope images to guide SAM segmentation.
* **Asynchronous Multi-Threaded Processing:** Smooth GUI performance with background segmentation and feature extraction.
* **Natural Image Sorting:** Processes files in natural numerical order (`1.PNG` $\rightarrow$ `100.PNG`).
* **Automated Feature Extraction:** Computes geometric, morphological, intensity, surface roughness (Ra, Rq, skewness, kurtosis), GLCM texture, fractal dimension, and Hu moments.
* **Calibration & Physical Unit Conversion:** Automatically converts pixel measurements to micrometers ($\mu\text{m}$) and square micrometers ($\mu\text{m}^2$).
* **Structured Output Export:** Generates structured CSV feature reports and splits segmented image assets into 5 distinct folders.

---

## Output Folder Structure

For every processed image directory, the script automatically creates the following subfolders:

```text
OUTPUT_DIR/
├── particle_features.csv      # CSV containing all extracted particle metrics
├── debug_log.csv              # Processing status and debug logs
├── clicked_points.json        # Saved prompt coordinates for reproducibility
└── <Relative_Path>/
    ├── 01_masks/              # Binary mask images (.png)
    ├── 02_fg_white/           # Segmented particle on a white background (.jpg)
    ├── 03_bg_only/            # Background image with particle removed (.jpg)
    ├── 04_fg_transparent/     # Segmented particle on transparent background (.png)
    └── 05_measurements/       # Visual overlays with bounding boxes, length (L), and width (W) (.png)
    └── 06_crop/               # Cropped objects (.jpg)

```

---

## Installation & Requirements

### 1. Prerequisites

Python **3.9+** is recommended. Install the required dependencies using `pip`:

```bash
pip install numpy opencv-python pandas scipy scikit-image ultralytics

```

### 2. SAM Weights

Ensure you have the SAM model weights file (`sam3.pt` or `sam2_b.pt` depending on your model version) 

Download sam3.pt directly from Hugging Face: https://huggingface.co/facebook/sam3/tree/main.

Place the downloaded sam3.pt file directly in the root directory of this project before running the script.

---

## Configuration

Before running the script, adjust the configuration variables at the top of the file:

```python
# =========================================================
# PATH & CALIBRATION CONFIGURATION
# =========================================================
INPUT_DIR = r"D:\Research\preprocessing code\Sam\Feature_extract_SAM3\ALL\Class T1"
OUTPUT_DIR = r"D:\Research\preprocessing code\Sam\Feature_extract_SAM3\ALL_extracted\T1"
JSON_PATH = r"D:\Research\preprocessing code\Sam\Feature_extract_SAM3\ALL_extracted\T1\clicked_points.json"

# Microscope Calibration (Microns per pixel)
# TRUE_MICRON_PER_PIXEL = Scale Bar Length (um) / Scale Bar Pixel Width
TRUE_MICRON_PER_PIXEL = 1.18  

# Feature Extraction Filtering Thresholds
MIN_PARTICLE_AREA_PX = 100       # Ignores noise smaller than 100 px
MAX_PARTICLE_AREA_RATIO = 0.85    # Excludes regions exceeding 85% of total image area

```

---

## User Controls & Workflow

Run the script from your terminal or IDE:

```bash
python sam_feature.py

```

### Interactive Window Controls

| Control | Action |
| --- | --- |
| **Left Click** | Add a prompt point onto a particle |
| **Right Click** or **`N`** | Complete current object and start marking the next object in the same image |
| **`Z`** or **Backspace** | Undo the last clicked point |
| **SPACE** or **ENTER** | Save all clicked points, queue the image for background feature extraction, and load the next image |
| **`S`** | Skip the current image |
| **`Q`** or **`ESC`** | Safely exit the program (waits for background processing to complete) |

---

## Extracted Features Reference

The output `particle_features.csv` records the following metrics per particle:

### 1. Metadata & Calibration

* `Filename`, `Relative_Path`, `Object_Index`, `Calibration_um_per_px`, `Status`

### 2. Dimensions & Shape Descriptors

* **`Length_px` / `Length_um**`: Longest dimension of minimum rotated bounding box.
* **`Width_px` / `Width_um**`: Shortest dimension of minimum rotated bounding box.
* **`Area_px` / `Area_um2**`: Surface area of particle.
* **`Perimeter_px` / `Perimeter_um**`: Boundary perimeter.
* **`Aspect_Ratio`**: $\text{Length} / \text{Width}$.
* **`Circularity`**: Boundary smoothness ($4\pi \times \text{Area} / \text{Perimeter}^2$).
* **`Solidity`**: Convexity ratio ($\text{Area} / \text{Convex Hull Area}$).
* **`Convexity`**: Roughness of perimeter ($\text{Convex Hull Perimeter} / \text{Perimeter}$).
* **`Extent`**: Bounding box filling ratio ($\text{Area} / (\text{Length} \times \text{Width})$).
* **`Roundness`**: Measure of circular approach ($4 \times \text{Area} / (\pi \times \text{Length}^2)$).
* **`Equivalent_Diameter_px` / `Equivalent_Diameter_um**`: Diameter of a circle with equivalent area.

### 3. Surface Roughness & Intensity

* **`Intensity_Mean` / `Intensity_Std**`: Mean grayscale brightness and standard deviation.
* **`Roughness_Ra`**: Arithmetical mean deviation of profile ($R_a$).
* **`Roughness_Rq`**: Root mean square roughness ($R_q$).
* **`Roughness_HAR`**: Skewness of intensity height distribution.
* **`Roughness_gamma2`**: Kurtosis of intensity height distribution.

### 4. GLCM Texture Analysis

* **`GLCM_Contrast`**, **`GLCM_Dissimilarity`**, **`GLCM_Homogeneity`**, **`GLCM_Energy`**, **`GLCM_Correlation`**: Computed over multiple distances ($[1, 3, 5]$) and orientations ($0^\circ, 45^\circ, 90^\circ, 135^\circ$).

### 5. Shape Complexity & Invariance

* **`Fractal_Dimension`**: Boundary complexity via box-counting method.
* **`Hu_Moment_1` to `Hu_Moment_7**`: Log-transformed scale, rotation, and translation-invariant shape moments.
