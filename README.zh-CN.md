<p align="center">
  <img src="docs/assets/markorder.svg" alt="MarkOrder" width="100%">
</p>

<p align="center"><strong>两种水印，哪一种先嵌入？</strong></p>

<p align="center">
  <a href="#快速开始"><img src="docs/assets/start.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>快速开始</strong></a>&emsp;
  <a href="https://pypi.org/project/markorder/"><img src="docs/assets/package.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>PyPI</strong></a>&emsp;
  <a href="https://github.com/charles335cs/MarkOrder/releases/latest"><img src="docs/assets/weights.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>模型权重</strong></a>&emsp;
  <a href="docs/order.md#python-api"><img src="docs/assets/code.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>Python 接口</strong></a>&emsp;
  <a href="README.md"><img src="docs/assets/language.svg" alt="" width="24" align="absmiddle">&nbsp;<strong>English</strong></a>
</p>

## <img src="docs/assets/problem.svg" alt="" align="absmiddle" width="34">问题说明

Alice 在照片中嵌入水印 A 后发布。Bob 下载这张照片，嵌入水印 B 后再次发布。从转发图中可以解码出两枚水印，但仅凭解码结果，无法判断它们的**嵌入顺序**。

<p align="center">
  <a href="docs/assets/introduction.png"><img src="docs/assets/introduction.png" width="100%" alt="Alice 在翠鸟照片中嵌入蓝色水滴水印。Bob 下载照片，加入红色花朵水印后转发。两枚水印均能成功解码。"></a>
</p>

**MarkOrder** 从一张 **256 × 256 的 RGB 双水印图像**中估计第二次嵌入的残差，减去该残差即可重建中间图像。判序时，两个候选解码器分别读取同一张重建图，解码结果与各自的参考消息比较。

## <img src="docs/assets/pipeline-icon.svg" alt="" align="absmiddle" width="34">模型流程

局部对比和统计特征共同提供残差方向，非对称交互分析进一步修正候选残差。

<p align="center">
  <a href="docs/assets/pipeline.png"><img src="docs/assets/pipeline.png" width="100%" alt="MarkOrder 通过交叉注意力融合 DINOv3 特征与像素线索，结合局部对比度、统计特征和非对称交互分析估计第二次嵌入的残差。解码器 A 和 B 在估计的中间图像上判序。"></a>
</p>

<p align="center">
  <a href="docs/assets/pipeline.pdf">查看矢量 PDF</a> &nbsp;·&nbsp; <a href="docs/order.md">如何判序</a>
</p>

## <img src="docs/assets/run.svg" alt="" align="absmiddle" width="34">快速开始

使用 Python 3.10 或更高版本，按设备安装对应的 PyTorch。支持 CPU 和具备 bfloat16 支持的 CUDA 设备。在终端中运行以下命令即可重建示例图像。

```bash
git clone https://github.com/charles335cs/MarkOrder.git
cd MarkOrder
python -m pip install -r requirements.txt
python -m markorder download --model order
python -m markorder reconstruct --image examples/test/monarch-1.png --output runs/monarch
```

重建图保存在 `runs/monarch/intermediate.png`。批量处理六张示例图时，用 `--manifest examples/test.csv` 替换 `--image` 及其路径，并指定一个新的输出目录。权重下载并校验后即可离线运行。

完整判序需要自行提供两种水印的解码器和各自的参考消息。通过 [Python 接口](docs/order.md#python-api) 调用，比特准确率更高的水印判为先嵌入。

[推理指南](docs/order.md) · [模型权重与校验值](weights/README.md) · [旧版残差评测](docs/evaluation.md)

## <img src="docs/assets/results.svg" alt="" align="absmiddle" width="34">COCO 与 DIV2K 泛化实验

使用公开的判序模型测试 **13 种水印方法**，共 78 对组合、156 个嵌入方向。每个方向都使用同一批 **2,048 张 COCO test2017 图像**或 **900 张 DIV2K 图像**。已见和未见指水印方法是否参与过模型训练。

| 方法组合 | 组合数 | COCO 判序准确率 ↑ | 差距 ↓ | AUROC ↑ | DIV2K 判序准确率 ↑ | 差距 ↓ | AUROC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 双已见 | 45 | 91.21% | 5.83 | 0.9513 | 88.84% | 8.55 | 0.9334 |
| 单未见 | 30 | 68.24% | 57.09 | 0.7534 | 66.62% | 57.20 | 0.7315 |
| 双未见 | 3 | 55.88% | 45.26 | 0.5672 | 52.54% | 41.30 | 0.5330 |
| **全部** | **78** | **81.02%** | **27.06** | **0.8604** | **78.90%** | **28.52** | **0.8403** |

在重建的中间图像上，先嵌入水印的比特准确率高于后嵌入水印时，判序正确。差距为各组合正反序准确率之差的绝对值取平均，单位为百分点。AUROC 先按组合计算，再取平均。

安装 NumPy 后，在仓库根目录运行 `python -m benchmarks.evaluate`，即可使用公开的逐图匹配比特数复算上表。

[评测说明与数据](benchmarks/README.md) · [COCO 热力图](benchmarks/coco/heatmap.png) · [DIV2K 热力图](benchmarks/div2k/heatmap.png) · [COCO 各组合结果](benchmarks/coco/pairs.csv) · [DIV2K 各组合结果](benchmarks/div2k/pairs.csv)

## <img src="docs/assets/samples.svg" alt="" align="absmiddle" width="34">旧版残差预测示例

以下示例和分数来自旧版模型，使用真实残差和余弦相似度。具体评分方式见[旧版评测协议](docs/evaluation.md)。

| 示&#8288;例&numsp;&numsp;&numsp;&numsp;&numsp;&numsp;&numsp;&numsp; | 输入的双水印图 | 先嵌入的残差 | 后嵌入的残差 | 残差变化 |
| :--- | :---: | :---: | :---: | :---: |
| **monarch-1** | <img src="examples/test/monarch-1.png" width="160" alt="双水印图 · monarch-1"> | <img src="examples/reference/monarch-1/first.png" width="160" alt="先嵌入 · monarch-1"> | <img src="examples/reference/monarch-1/second.png" width="160" alt="后嵌入 · monarch-1"> | <img src="examples/reference/monarch-1/change.png" width="160" alt="残差变化 · monarch-1"> |
| **lighthouse-1** | <img src="examples/test/lighthouse-1.png" width="160" alt="双水印图 · lighthouse-1"> | <img src="examples/reference/lighthouse-1/first.png" width="160" alt="先嵌入 · lighthouse-1"> | <img src="examples/reference/lighthouse-1/second.png" width="160" alt="后嵌入 · lighthouse-1"> | <img src="examples/reference/lighthouse-1/change.png" width="160" alt="残差变化 · lighthouse-1"> |
| **fox-1** | <img src="examples/test/fox-1.png" width="160" alt="双水印图 · fox-1"> | <img src="examples/reference/fox-1/first.png" width="160" alt="先嵌入 · fox-1"> | <img src="examples/reference/fox-1/second.png" width="160" alt="后嵌入 · fox-1"> | <img src="examples/reference/fox-1/change.png" width="160" alt="残差变化 · fox-1"> |

每行的两张残差图共用色阶。**残差变化**显示两次预测残差在 RGB 三个通道上的平均绝对差。每张变化图单独设置色阶，越亮表示该处差异越大。

[查看全部六个示例和实际嵌入顺序](examples/README.md) · [示例清单](examples/test.csv) · [参考热图](examples/reference)

## <img src="docs/assets/results.svg" alt="" align="absmiddle" width="34">旧版残差评测结果

我们在同一批 512 张 COCO test2017 图像上，用同一份模型权重测试了 21 对水印方法。每对方法都测试了两个嵌入方向。上方的公开示例独立于这组基准测试。

| 水印方法 | 组合数 | 测试图像数 | 判序准确率 ↑ |
| :--- | ---: | ---: | :--- |
| 双已见 | 15 | 15,360 | <img src="docs/assets/seen.svg" alt="" width="150">&ensp; **92.90%** |
| 双未见 | 6 | 6,144 | <img src="docs/assets/unseen.svg" alt="" width="150">&ensp; **72.14%** |

**已见**和**未见**指水印方法是否参与过训练。这 512 张测试底图均未用于模型开发。

<details>
<summary><strong>水印方法与评分规则</strong></summary>

- **已见方法**包括 CIN、RivaGan、SepMark、StegaStamp、TrustMark 和 WatermarkAnything。
- **未见方法**包括 DWTDCT、MBRS、Robust-Wide 和 VINE。

评测时，分别计算预测残差按原顺序、交换顺序与实际 RGB 变化匹配的平均余弦相似度。两个嵌入方向的准确率可能不同。模型不预测水印算法名称。

</details>

[汇总表](results/benchmark.csv) · [逐图匹配分差](results/per_image.csv) · [评测协议](docs/evaluation.md)

### 运行旧版残差评测

使用 Python 3.10 或更高版本，并按设备安装对应的 PyTorch。支持 CPU 和具备 bfloat16 支持的 CUDA 设备。

```bash
python -m pip install .
markorder download --model legacy
markorder infer --image photo.png --output runs/photo
```

把 `photo.png` 换成原尺寸为 **256 × 256 的 RGB 图像**，建议使用无损 PNG。每次运行请指定新的输出目录。使用 `--device cpu` 可指定 CPU 推理。

[模型压缩包](https://github.com/charles335cs/MarkOrder/releases/tag/weights) 已包含 DINOv3 ViT-B/16 主干，首次下载并校验后即可离线推理。[权重路径与离线安装](weights/README.md)

<details>
<summary><strong>用 Python 读取残差</strong></summary>

打开 `first.png` 和 `second.png` 查看热图。定量比较时请使用 `residuals.npz` 中的有符号 float32 数组。两组数组的形状均为 `(256, 256, 3)`，单位为 RGB 像素值。

```python
import numpy as np

with np.load("runs/photo/residuals.npz") as data:
    first, second = data["first"], data["second"]
    change = np.abs(second - first).mean(axis=-1)
```

也可以[在 Python 中加载模型](docs/evaluation.md#python-api)，直接调用 `model.predict("photo.png")`。

</details>

<details>
<summary><strong>从源码运行全部六个示例</strong></summary>

```bash
git clone https://github.com/charles335cs/MarkOrder.git
cd MarkOrder
python -m pip install -r requirements.txt
python tools/download_weights.py
python infer.py --image examples/test/monarch-1.png --output runs/first
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --predictions runs/gallery
```

在仓库根目录运行 `python -m pip install .` 可以从源码安装命令行工具。如果已有权重文件，可以把环境变量 `MARKORDER_WEIGHTS` 设为它的绝对路径，或在推理时用 `--weights` 指定路径。

</details>

<details>
<summary><strong>复核基准结果</strong></summary>

在仓库根目录运行以下命令，根据已发布的逐图分差，分别统计整体、各组合和各嵌入方向的准确率。

```bash
python tools/summarize.py
python tools/summarize.py --by pair
python tools/summarize.py --by direction
```

如果要给新预测结果评分，还需提供原图和中间图。详见[自定义清单格式](docs/evaluation.md#score-a-new-set)。

</details>
