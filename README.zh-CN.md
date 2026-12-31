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

### 判断嵌入顺序

通过 [Python 接口](docs/order.md#python-api) 提供两种水印的解码器。**两种水印的参考消息可以分别留空。** 已知原始嵌入消息时，直接传入即可。省略某条消息或传入 `None`、`""` 时，MarkOrder 会用对应的解码器从原始双水印共存图像中解码，将结果作为该水印的参考消息。

```python
from markorder import load_order_model

model = load_order_model()
path = "examples/test/monarch-1.png"

# 两条消息均留空
result = model.predict_order(path, decode_a, decode_b)

# 已知两条原始嵌入消息时，改用下面这行
# result = model.predict_order(path, decode_a, message_a, decode_b, message_b)
print(result.order)
```

如果只提供一条原始消息，模型仅从共存图像中解码另一条。判序时，两个解码器对同一张重建中间图像解码，分别与各自的参考消息比较，比特准确率较高的水印判为先嵌入。

[推理指南](docs/order.md) · [模型权重与校验值](weights/README.md) · [泛化实验](benchmarks/README.md)

## <img src="docs/assets/results.svg" alt="" align="absmiddle" width="34">COCO 与 DIV2K 泛化实验

使用公开的判序模型测试 **13 种水印方法**，共 78 对组合、156 个嵌入方向。每个方向都使用同一批 **2,048 张 COCO test2017 图像**或 **900 张 DIV2K 图像**。已见和未见指水印方法是否参与过模型训练。下表使用原始嵌入消息作为参考。

| 方法组合 | 组合数 | COCO 判序准确率 ↑ | 差距 ↓ | AUROC ↑ | DIV2K 判序准确率 ↑ | 差距 ↓ | AUROC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 双已见 | 45 | 91.21% | 5.83 | 0.9513 | 88.84% | 8.55 | 0.9334 |
| 单未见 | 30 | 68.24% | 57.09 | 0.7534 | 66.62% | 57.20 | 0.7315 |
| 双未见 | 3 | 55.88% | 45.26 | 0.5672 | 52.54% | 41.30 | 0.5330 |

在重建的中间图像上，先嵌入水印的比特准确率高于后嵌入水印时，判序正确。差距为各组合正反序准确率之差的绝对值取平均，单位为百分点。AUROC 先按组合计算，再取平均。

安装 NumPy 后，在仓库根目录运行 `python -m benchmarks.evaluate`，即可使用公开的逐图匹配比特数复算上表。

[评测说明与数据](benchmarks/README.md) · [COCO 热力图](benchmarks/coco/heatmap.png) · [DIV2K 热力图](benchmarks/div2k/heatmap.png) · [COCO 各组合结果](benchmarks/coco/pairs.csv) · [DIV2K 各组合结果](benchmarks/div2k/pairs.csv)

## <img src="docs/assets/robustness.svg" alt="" align="absmiddle" width="34">鲁棒性

当两种水印方法都用于训练时，MarkOrder 对两次嵌入之间的 **JPEG 压缩、图像缩放和中心裁剪** 具有一定的鲁棒性。

| JPEG 压缩 | 图像缩放 | 中心裁剪 |
| :---: | :---: | :---: |
| [![两次嵌入之间经过 JPEG 压缩的蝴蝶图](examples/robustness/monarch-jpeg50-between.png)](examples/robustness/monarch-jpeg50-between.png) | [![两次嵌入之间经过缩放的灯塔图](examples/robustness/lighthouse-resize50-between.png)](examples/robustness/lighthouse-resize50-between.png) | [![两次嵌入之间经过中心裁剪的狐狸图](examples/robustness/fox-crop70-between.png)](examples/robustness/fox-crop70-between.png) |

[测试代码](benchmarks/robustness.py) · [运行说明](benchmarks/README.md#robustness) · [示例输入图](examples/robustness)

## <img src="docs/assets/samples.svg" alt="" align="absmiddle" width="34">定性结果

<p align="center">
  <a href="docs/assets/figure-7.png"><img src="docs/assets/figure-7.png" width="100%" alt="图 7。COCO 和 DIV2K 的示例按双已见、单未见和双未见分组。每组相邻两列展示同一张底图上两种相反的水印嵌入顺序。"></a>
</p>

**图 7.** 在（a）COCO 和（b）DIV2K 上，对比两种嵌入顺序下第二道水印的真实残差与预测残差。最后两行分别给出两个解码器在重建中间图像上的比特准确率（%）和模型预测的嵌入顺序。

<p align="center">
  <a href="docs/assets/figure-7.pdf">查看矢量 PDF</a> &nbsp;·&nbsp; <a href="docs/assets/figure-7.png">查看高清 PNG</a>
</p>
