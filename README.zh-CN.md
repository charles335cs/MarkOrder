<h1 align="center">MarkOrder</h1>

<p align="center"><strong>从单张双水印图像估计两次水印的嵌入顺序</strong></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#可视化示例">可视化示例</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="weights/README.md">模型权重</a> ·
  <a href="docs/evaluation.md">Python 接口</a>
</p>

两种水印算法都未知时，能否判断谁先嵌入？**MarkOrder** 只输入一张 **256 × 256 的 RGB 双水印图像**，按先后顺序输出两次嵌入产生的有符号 RGB 残差估计。推理无需原图、中间图、水印算法名、消息或解码器。

在同一批 512 张图像上，两种水印方法都参与过训练时，判序准确率为 **92.90%**。两种方法均未参与训练时，准确率为 **72.14%**。评测通过预测残差和真实嵌入变化的匹配关系判断顺序。模型不输出水印算法名。

## 可视化示例

| 示例&numsp;&numsp;&numsp;&numsp;&numsp;&numsp;&numsp;&numsp; | 输入的双水印图 | 先嵌入的残差 | 后嵌入的残差 | 残差变化 |
| :--- | :---: | :---: | :---: | :---: |
| **monarch-1** | <img src="examples/test/monarch-1.png" width="160" alt="双水印图 · monarch-1"> | <img src="examples/reference/monarch-1/first.png" width="160" alt="先嵌入 · monarch-1"> | <img src="examples/reference/monarch-1/second.png" width="160" alt="后嵌入 · monarch-1"> | <img src="examples/reference/monarch-1/change.png" width="160" alt="残差变化 · monarch-1"> |
| **lighthouse-1** | <img src="examples/test/lighthouse-1.png" width="160" alt="双水印图 · lighthouse-1"> | <img src="examples/reference/lighthouse-1/first.png" width="160" alt="先嵌入 · lighthouse-1"> | <img src="examples/reference/lighthouse-1/second.png" width="160" alt="后嵌入 · lighthouse-1"> | <img src="examples/reference/lighthouse-1/change.png" width="160" alt="残差变化 · lighthouse-1"> |
| **fox-1** | <img src="examples/test/fox-1.png" width="160" alt="双水印图 · fox-1"> | <img src="examples/reference/fox-1/first.png" width="160" alt="先嵌入 · fox-1"> | <img src="examples/reference/fox-1/second.png" width="160" alt="后嵌入 · fox-1"> | <img src="examples/reference/fox-1/change.png" width="160" alt="残差变化 · fox-1"> |

每行的两张残差图共用色阶。**残差变化**显示两次预测残差在 RGB 三个通道上的平均绝对差。每张变化图单独设置色阶，越亮表示该处差异越大。

评测使用保留正负号的 RGB 残差数组。公开示例独立于下方的基准测试。

[全部六个示例和实际嵌入顺序](examples/README.md) · [示例清单](examples/test.csv) · [参考热图](examples/reference)

## 实验结果

两组均使用同一份模型权重、相同的 512 张 COCO test2017 留出底图。每对水印方法都测试了两个嵌入方向。

| 水印方法 | 组合数 | 双水印成图数 | 判序准确率 ↑ |
| :--- | ---: | ---: | ---: |
| 双已见 | 15 | 15,360 | **92.90%** |
| 双未见 | 6 | 6,144 | **72.14%** |

- **已见方法**包括 CIN、RivaGan、SepMark、StegaStamp、TrustMark 和 WatermarkAnything。
- **未见方法**包括 DWTDCT、MBRS、Robust-Wide 和 VINE。

评测时，分别计算预测残差按原顺序、交换顺序与真实残差匹配的平均余弦相似度。原顺序更高记 1 分，相等记 0.5 分，交换后更高记 0 分。两个嵌入方向的准确率可能不同。

[汇总表](results/benchmark.csv) · [逐图匹配分差](results/per_image.csv) · [评测协议](docs/evaluation.md)

## 快速开始

使用 Python 3.10 或更高版本，按设备安装对应的 PyTorch。支持 CPU 和具备 bfloat16 支持的 CUDA 设备。[模型压缩包](https://github.com/charles335cs/MarkOrder/releases/tag/weights) 已包含 DINOv3 ViT-B/16 主干，首次下载并校验后即可离线推理。

```bash
git clone https://github.com/charles335cs/MarkOrder.git
cd MarkOrder
python -m pip install -r requirements.txt
python tools/download_weights.py
python infer.py --image examples/test/monarch-1.png --output runs/first
```

将示例路径换成自己的原尺寸 256 × 256 RGB 图像，建议使用无损 PNG。每次运行请指定新的输出目录。使用 `--device cpu` 可以指定 CPU 推理。

打开 `runs/first/first.png` 和 `runs/first/second.png` 查看热图。通过以下代码读取以 RGB 像素值为单位的 float32 有符号残差。

```python
import numpy as np

with np.load("runs/first/residuals.npz") as data:
    first, second = data["first"], data["second"]
    print(first.shape, second.shape)
```

### 安装命令行工具

在仓库根目录运行 `python -m pip install .`，即可在其他目录使用 MarkOrder。把下面的 `photo.png` 换成待测图片的路径。

```bash
markorder download
markorder infer --image photo.png --output runs/photo
```

如果已通过上面的脚本下载权重，可以跳过下载，在推理时用 `--weights` 指定权重文件的绝对路径，或设置环境变量 `MARKORDER_WEIGHTS`。详见[权重路径](weights/README.md)和 [Python 调用](docs/evaluation.md#python-api)。

### 运行全部示例和复核基准结果

```bash
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --predictions runs/gallery
python tools/summarize.py
python tools/summarize.py --by direction
```

前两条命令对六张示例图推理和评分。后两条命令根据已发布的逐图分差复算整体和分方向的准确率。只有评分需要原图和中间图。详见 [Python 调用及自定义清单](docs/evaluation.md)。
