<h1 align="center">MarkOrder</h1>

<p align="center"><strong>Estimating the order of two watermarks from one image</strong></p>

MarkOrder takes a single 256 × 256 RGB image and estimates two signed RGB residuals, one for the first embedding and one for the second. It uses a frozen DINOv3 ViT-B/16 encoder. The image is the only model input.

This repository is for inference and evaluation. The [DINOv3 license](LICENSES/DINOv3.md) covers the DINOv3 materials.
