# CLIP-ReID Multi-Head KP-RPE 改动说明

本文档说明本仓库如何在尽量保持原版 CLIP-ReID 结构、训练流程和预训练权重兼容性的前提下，将人体关键点相对位置编码加入 CLIP ViT-B/16 的 Self-Attention。

## 1. 修改范围

本次修改只增强视觉 Transformer 内部的 token 交互，不增加 local branch、pose branch、关键点分类或重建损失，也不改变 text encoder 和 ReID Head。

涉及文件如下：

| 文件 | 修改内容 |
| --- | --- |
| `model/clip/model.py` | 实现 `KPRPEGenerator`、兼容 CLIP 参数的 `KPRPEAttention`，并在视觉 Transformer block 中传播 KP-RPE |
| `model/make_model_clipreid.py` | 增加 `keypoints` 模型接口并向 image encoder 传递关键点 |
| `datasets/make_dataloader_clipreid.py` | 为数据集后续追加关键点 tensor 预留 collate 接口，不负责读取关键点文件 |
| `processor/processor_clipreid_stage1.py` | Stage1 提取 image feature 时传入可选关键点 |
| `processor/processor_clipreid_stage2.py` | Stage2 训练、验证和推理时传入可选关键点 |
| `config/defaults.py` | 增加 KP-RPE 默认配置 |
| `configs/person/vit_clipreid.yml` | 增加 ViT-B/16 实验配置示例 |
| `tests/test_kp_rpe.py` | 检查输出、bias shape、CLS padding、零 alpha 等价性和输入校验 |

## 2. 配置

```yaml
MODEL:
  KP_RPE: True
  NUM_KEYPOINTS: 30
  USE_KP_CONFIDENCE: False
  KEYPOINTS_NORMALIZED: True
  KP_RPE_HIDDEN_DIM: 128
```

- `KP_RPE=False`：不创建 KP-RPE generator，可作为原 CLIP-ReID baseline。
- `NUM_KEYPOINTS`：每张图片的关键点数量，默认 30。
- `USE_KP_CONFIDENCE=False`：严格的 xy baseline，confidence 不参与计算。
- `USE_KP_CONFIDENCE=True`：使用 confidence 对每个关键点对应的相对位置特征进行 gating。
- `KEYPOINTS_NORMALIZED=True`：输入已经是 `x / width, y / height`；若数据集给出像素坐标，则设为 `False`，视觉编码器会按当前图片宽高归一化。
- `KP_RPE_HIDDEN_DIM`：KP-RPE generator 中 MLP 的隐藏维度。

三组推荐消融配置为：

1. 原 CLIP-ReID：`KP_RPE=False`；
2. CLIP-ReID + KP-RPE xy：`KP_RPE=True, USE_KP_CONFIDENCE=False`；
3. confidence-aware KP-RPE：`KP_RPE=True, USE_KP_CONFIDENCE=True`。

## 3. 数据接口

模型接口为：

```python
features = model(images, keypoints=keypoints)
```

关键点 tensor 应满足：

```text
keypoints.shape = [B, K, 3]
keypoints[..., 0] = x
keypoints[..., 1] = y
keypoints[..., 2] = confidence
```

当前版本没有实现关键点文件读取。后续在 `ImageDataset.__getitem__` 中接入关键点时，应在原有五个返回值之后追加关键点：

```python
return image, pid, camid, viewid, image_path, keypoints
```

其中单张图片的 `keypoints.shape` 为 `[K, 3]`。现有 collate 函数会把它堆叠为 `[B, K, 3]`。如果 dataset 仍只返回原来的五个值，processor 会自动使用 `keypoints=None`，原训练和推理代码仍可运行。

> 注意：随机水平翻转、padding 和 crop 会改变关键点坐标。正式接入 dataset 时，必须让图像几何增强和关键点坐标使用相同的变换；仅在 collate 阶段加载未经变换的坐标是不正确的。

## 4. Tensor 数据流

以输入 `H=256, W=128`、patch size/stride 为 16、`K=30` 为例：

```text
images                         [B, 3, 256, 128]
keypoints                      [B, 30, 3]
normalized keypoint P          [B, 30, 2]
patch grid                     16 x 8
patch center mesh M            [128, 2]
D = M - P                      [B, 128, 30, 2]
flatten(D)                     [B, 128, 60]
per-head patch embedding       [B, heads, 128, rpe_dim]
patch-to-patch KP-RPE bias     [B, heads, 128, 128]
CLS padded attention bias      [B, heads, 129, 129]
```

patch center 使用每个网格单元的中心，并归一化至 `[0, 1]`：

```python
x_center = (column + 0.5) / grid_w
y_center = (row + 0.5) / grid_h
```

相对位置为：

```python
D = M[None, :, None, :] - P[:, None, :, :]
```

当 confidence 模式开启时，对每个关键点对应的两个相对坐标分量进行 gating：

```python
D = D * confidence[:, None, :, None]
```

低置信度关键点因此被抑制，而不是被错误地移动到 `(0, 0)`。

## 5. Multi-Head KP-RPE

`KPRPEGenerator` 首先把每个 patch 的 `[2K]` 相对位置向量映射为每个 attention head 独立的低维 embedding，然后使用 embedding 的两两相似度形成：

```text
kp_rpe_bias.shape = [B, heads, N, N]
```

每个视觉 Transformer layer 都有独立的 generator，因此不同 layer、不同 head 可以学习不同的关键点相对位置模式。这不是关键点 feature concat、关键点 pooling 或额外 pose branch；生成结果直接作用于 Self-Attention logits。

## 6. Attention 中的注入位置

`KPRPEAttention` 继续使用 CLIP 原始 packed QKV 参数，显式执行：

```python
qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
q, k, v = qkv.chunk(3, dim=-1)

attn_logits = q @ k.transpose(-2, -1) / sqrt(head_dim)
attn_logits = attn_logits + kp_rpe_bias
attn = softmax(attn_logits, dim=-1)
output = attn @ v
output = self.out_proj(output)
```

因此 KP-RPE 的注入点严格位于 softmax 之前。

## 7. CLS token 处理

KP-RPE 只作用于 patch↔patch。`[B, heads, N, N]` patch bias 在 token 维度左侧和顶部补零，变为 `[B, heads, N+1, N+1]`：

```text
CLS   -> CLS     0
CLS   -> Patch   0
Patch -> CLS     0
Patch -> Patch   KP-RPE
```

CLS 不会被人为赋予空间坐标。视觉编码器仍返回 `x11`、`x12`、`xproj`，ReID 模型仍用 `[:, 0]` 取得 CLS 特征，并继续经过原 BNNeck、classifier 和 loss 流程。

原 CLIP absolute positional embedding 也仍然保留：

```python
x = x + self.positional_embedding.to(x.dtype)
```

KP-RPE 是额外的动态 attention bias，不替代 absolute positional embedding。

## 8. 安全初始化与无关键点模式

每个视觉 Transformer block 含有一个按 head 划分的可学习参数：

```python
self.kp_alpha = nn.Parameter(torch.zeros(num_heads))
```

实际使用的 bias 是：

```python
kp_rpe_bias = kp_alpha[None, :, None, None] * kp_rpe_bias
```

所以刚载入 CLIP checkpoint 时，即使提供 keypoints，KP-RPE 对 logits 的初始贡献仍为零；训练后各 layer/head 可以自行学习强度。

当 `keypoints=None` 时，不生成 relative positions，并直接调用原 `nn.MultiheadAttention` forward：

```python
if relative_positions is None:
    return self.attn(x, x, x, need_weights=False)[0]
```

这一路径适合直接执行 baseline 与 KP-RPE 消融。

## 9. CLIP 预训练权重兼容性

自定义 attention 继承 `nn.MultiheadAttention`，没有重命名或改变以下原始参数的 shape：

```text
visual.conv1
visual.class_embedding
visual.positional_embedding
visual.transformer.resblocks.*.attn.in_proj_weight
visual.transformer.resblocks.*.attn.in_proj_bias
visual.transformer.resblocks.*.attn.out_proj.*
visual.transformer.resblocks.*.ln_1.*
visual.transformer.resblocks.*.ln_2.*
visual.transformer.resblocks.*.mlp.*
visual.ln_post
visual.proj
```

checkpoint 使用 `strict=False` 加载，并打印：

```text
CLIP checkpoint missing_keys: ...
CLIP checkpoint unexpected_keys: ...
```

对于原版 CLIP checkpoint，预期 missing keys 主要是：

```text
visual.transformer.resblocks.*.kp_alpha
visual.transformer.resblocks.*.kp_rpe_generator.mlp.*
```

原 CLIP 参数不应大量 missing，也不应因为 shape 不匹配而跳过。text encoder 的 module 与 forward 均未加入 KP-RPE。

## 10. Stage1 / Stage2

### Stage1

Stage1 在缓存 image feature 时把 batch 中可选的 keypoints 传给视觉编码器；PromptLearner、text encoder 和双向图文对齐 loss 保持不变。

### Stage2

Stage2 将 keypoints 传入视觉编码器，KP-RPE generator 和 `kp_alpha` 作为模型参数参与优化；原 ID loss、Triplet loss、I2T loss、BNNeck、classifier 及预先计算 text feature 的逻辑均保留。

验证和推理也使用同一可选接口，确保训练时启用 KP-RPE 后可以在评估阶段提供对应关键点。

## 11. 最小 forward 示例

以下示例假设已经通过项目配置创建模型：

```python
import torch

B, K, H, W = 2, 30, 256, 128
images = torch.randn(B, 3, H, W, device="cuda")
keypoints = torch.rand(B, K, 3, device="cuda")

model.eval()
with torch.no_grad():
    baseline_feature = model(images, keypoints=None)
    kp_rpe_feature = model(images, keypoints=keypoints)

print(baseline_feature.shape)
print(kp_rpe_feature.shape)
```

也可以只测试视觉编码器：

```python
with torch.no_grad():
    x11, x12, xproj = model.image_encoder(images, keypoints=keypoints)

assert x11.shape == (B, 129, 768)
assert x12.shape == (B, 129, 768)
assert xproj.shape == (B, 129, 512)
```

## 12. 测试

安装项目所需的 PyTorch、pytest 和 yacs 后执行：

```bash
pytest -q tests/test_kp_rpe.py
```

测试覆盖：

- `keypoints=None` forward；
- 零初始化 `kp_alpha` 下 baseline 与 KP-RPE 输出近似等价；
- relative positions 的 `[B, N, 2K]` shape；
- patch bias 的 `[B, heads, N, N]` shape；
- CLS padding 后 `[B, heads, N+1, N+1]` shape；
- CLS 行和列严格为零；
- confidence-aware 模式；
- 错误关键点数量的输入校验。
