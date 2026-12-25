# People Detection and Crowd Counting (MATLAB)

A classical computer vision mini-project in **MATLAB** that detects and counts people in images by combining **lighting/contrast normalization**, **Viola–Jones cascade detectors** (frontal face + upper body), **face-to-body spatial matching**, and **duplicate suppression**.

---

## Pipeline Overview

1. **Image Acquisition:** Interactive file picker (`uigetfile`) supporting `.jpg`, `.jpeg`, `.png`, and `.bmp` images.
2. **Lighting & Contrast Normalization:**
   - Grayscale conversion (`rgb2gray`)
   - Gamma correction (`imadjust`, $\gamma = 0.65$)
   - CLAHE contrast enhancement (`adapthisteq`, `ClipLimit = 0.03`, `NumTiles = [12 12]`)
3. **Frontal Face Detection:** `vision.CascadeObjectDetector('FrontalFaceCART')` (`MinSize = [35 35]`, `ScaleFactor = 1.08`, `MergeThreshold = 3`).
4. **Upper-Body Detection:** `vision.CascadeObjectDetector('UpperBody')` (`MinSize = [50 50]`, `ScaleFactor = 1.1`, `MergeThreshold = 4`).
5. **Face-to-Body Matching:** Avoids double-counting by discarding upper-body boxes that spatially match an already detected frontal face (horizontal alignment within `0.40 * body_w` and vertical alignment in the upper body region).
6. **Duplicate Suppression:** Area-prioritized overlap suppression using `bboxOverlapRatio` (`overlap > 0.45` and horizontal center distance `< 0.25 * avg_w`).
7. **Counting & Visualization:** Draws labeled green bounding boxes (`Person 1`, `Person 2`, ...) on the original image and prints summary statistics to the MATLAB console.

---

## Project Structure

```text
projet image/
├── ppl.m                         # Main MATLAB detection and counting script
├── CrowdCount_Presentation.pptx  # Project presentation slides
├── 1.jpg                         # Sample test image 1
├── 2.jpg                         # Sample test image 2
└── 3.jpg                         # Sample test image 3
```

---

## Requirements & Downloads

- **[MATLAB](https://www.mathworks.com/products/matlab.html)** (R2018b or newer recommended)
- **[Image Processing Toolbox](https://www.mathworks.com/products/image.html)** (`imadjust`, `adapthisteq`, `rgb2gray`)
- **[Computer Vision Toolbox](https://www.mathworks.com/products/computer-vision.html)** (`vision.CascadeObjectDetector`, `bboxOverlapRatio`)

---

## Usage

1. Open MATLAB and set the current working directory to this project folder.
2. Run the script:
   ```matlab
   ppl
   ```
3. Select one of the sample images (`1.jpg`, `2.jpg`, `3.jpg`) or any image of your choice in the file dialog.
4. View the three output figures (**Original Image**, **Enhanced Image**, and **People Detection Results**) along with the total detected count in the command window.

---

## Author

**Haydar Medi** — LTIC 3, Faculté des Sciences de Tunis (FST)
