# Transformer from Scratch — 英→意神经机器翻译

> 一个**不依赖任何高层封装、纯 PyTorch 手写**的 Encoder–Decoder Transformer 机器翻译系统，在 OPUS Books 英–意平行语料上从零训练。
> 项目目标不是刷分，而是**逐部件实现并跑通 Transformer**（注意力、LayerNorm、残差、位置编码、训练循环、分词、贪心解码），完整复现《Attention Is All You Need》的核心架构。

---

## 项目概述 (Overview)

本项目实现了一个完整的 Seq2Seq 翻译管线：**读入英文句子 → WordLevel 分词 → Transformer 编码-解码 → 逐词生成意大利文**。全部模型组件（多头注意力、前馈块、残差连接、位置编码、投影层）均为手写 `nn.Module`，训练循环、checkpoint、TensorBoard 可视化、贪心解码推理均为自研代码。最终在 RTX 4060 上以约 19 分钟/epoch 的速度完成训练，`train_loss` 从 ~6.7 稳定收敛至 ~5.0，并能生成语法正确的意大利语译文。

---

## 系统架构与关键实现 (Architecture & Key Highlights)

### 架构流程

```
英文原文
  │  WordLevel 分词 (tokenizer_en.json)
  ▼
encoder_input = [SOS] + tokens + [EOS] + [PAD]…   (pad 到 seq_len=350)
  │  InputEmbedding (×√d_model) + 正弦 PositionEncoding
  ▼
Encoder ×6  ──[ 多头自注意力 → FFN ]，每层 Pre-Norm 残差
  │
  ▼  encoder_output
Decoder ×6  ──[ 掩码自注意力 → 交叉注意力 → FFN ]，每层 Pre-Norm 残差
  │  输入 = [SOS] + 译文tokens + [PAD]…  (causal mask)
  ▼
ProjectionLayer (Linear → log_softmax) → 词表分布
  │  训练: 与 label 做 CrossEntropyLoss
  │  推理: greedy_decode 逐词 argmax，遇 [EOS] 停止
  ▼
意大利译文
```

### 模型配置（`model.py` / `config.py`）

| 组件 | 实现要点 |
|---|---|
| `MultiHeadAttention` | `d_model=512, h=8, d_k=64`；`masked_fill_(mask==0, -1e9)` 实现掩码 |
| `PositionEncoding` | 标准正弦/余弦位置矩阵，`register_buffer` 固定不参与训练 |
| `ResidualConnection` | **Pre-Norm** 结构：`x + dropout(sublayer(norm(x)))` |
| `Encoder/Decoder` | 各 6 层，Decoder 含 masked self-attn + cross-attn + FFN 三条残差 |
| `ProjectionLayer` | `Linear(d_model, tgt_vocab)` + `log_softmax` |
| 初始化 | 所有 `dim>1` 参数 `xavier_uniform_` |

### 数据管道与分词策略（`dataset.py` / `train.py`）

- **语料**：`opus_books` en–it 平行书摘，32,332 句对，已离线导出至 `data/opus_books_en_it`（见踩坑 §3）。
- **分词**：源/目标各训一个 **WordLevel** 分词器（`Whitespace` 预分词，特殊符 `[UNK]/[PAD]/[SOS]/[EOS]`，`min_frequency=2`），持久化为 `tokenizer_{lang}.json`，保证词→ID 映射跨运行稳定（与模型权重配对）。
- **样本构造**（`BillingualDataset`）：encoder/decoder/label 三路张量统一 pad 到 `seq_len=350`，并生成 `encoder_mask`（padding 掩码）与 `decoder_mask`（padding ∩ causal 掩码）。
- **切分**：90% 训练 / 10% 验证；验证集 `batch_size=1` 供贪心解码逐条展示。

### 训练成果

5 个 epoch（RTX 4060，~19 min/epoch，3.2 it/s），`train_loss` 由 ~6.7 单调下降至 ~5.0，曲线健康、无发散：

![train_loss 收敛曲线（TensorBoard）](assets/train_loss_tensorboard.png)

---

## 技术亮点与踩坑重构 (Technical Challenges & Solutions)

> 完整清单见 [`CODE_REVIEW.md`](CODE_REVIEW.md)。以下挑 4 个最具代表性的问题。

### 1. 魔术方法 / 属性误用导致的「静默致命」bug

- **问题**：`LayerNomalization` 的构造函数误写为 `__int__`，导致 `__init__` 从未执行、参数全未创建；`MultiHeadAttention` 中 `key.shape(0)` 把 `torch.Size` 属性当方法调用；`nn.Module([...])` 误用（应为 `nn.ModuleList`）。这类错误不读代码极难发现，但运行必崩。
- **方案**：逐个按 Traceback 定位修复（`__init__`、`shape[0]`、`nn.ModuleList`），并用全文正则（如 `\.shape\(`）扫清同类隐患。
- **收获**：「属性当方法」「魔术方法拼写」是手写框架的高频坑；修完一处要全局搜同类写法，避免跑到一半再炸。

### 2. 旧版核心包的传递依赖冲突

- **问题**：`requirements.txt` 锁了 `datasets==2.15.0` 但没锁其下游，pip 拉到新版后连环报错：`HfFolder` ImportError（hub≥0.27 移除）、`aiohttp≥3.10` 导入期建 SSL 上下文崩 Windows 证书库、`numpy 2.x` 与 torch 2.0.1 的 ABI 不兼容。
- **方案**：显式固定同代传递依赖：`huggingface_hub==0.19.3`、`aiohttp==3.9.5`、`numpy<2`、`certifi==2024.2.2`。
- **收获**：对锁旧版核心包的项目，**传递依赖必须一起固定**，否则复现必踩「核心包没变、环境变了」的坑。

### 3. 网络不稳 → 彻底离线化（`save_to_disk`/`load_from_disk`）

- **问题**：`load_dataset` 每次启动都联网查元信息；老版 `huggingface_hub` 的内部 session 与本地代理 TLS 不兼容，报 `SSLZeroReturnError`，代理/镜像/`HF_HUB_OFFLINE` 均无效。
- **方案**：首次（代理恰好可用时）缓存的 arrow 文件用 `Dataset.from_file()` 读出，`save_to_disk` 到 `data/opus_books_en_it`；`get_ds` 改为 `load_from_disk`，**从此完全不碰网络**。
- **收获**：对抗网络不稳定，一次性把数据导出为本地文件比任何代理/镜像配置都稳，且支持断网训练。

### 4. CPU→GPU 零代码迁移 + `seq_len` 约束

- **问题**：环境是 `torch 2.0.1+cpu`；且为提速把 `seq_len` 降到 128 后触发 `Sentence is too long`（最长句 309 token > 128-2）。
- **方案**：代码无需改（`torch.cuda.is_available()` 自动检测），仅重装 CUDA 版 torch——注意 **2.0.1 无 cu121 轮子**，选 `cu118`；`seq_len` 恢复 350（下限 = 最长句 token 数 + 2）。
- **收获**：切 GPU 核心是装对 cu 轮子（注意 torch 版本与 cu 的对应）；`seq_len` 是 CPU 时代的提速手段，GPU 时代不必牺牲它。

---

## 快速上手 (Quick Start)

### 环境

```powershell
# Python 3.9，建议 conda 虚拟环境
conda create -n transformer-from-scratch python=3.9 && conda activate transformer-from-scratch

pip install -r requirements.txt
# GPU 版 PyTorch（2.0.1 对应 cu118；官方源慢可用阿里云镜像 -f https://mirrors.aliyun.com/pytorch-wheels/cu118/）
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

### 训练

```powershell
python train.py            # 数据离线加载，自动选 cuda/cpu，每 epoch 存 weights/tmodel_XX.pt
```

断点续训：把 `config.py` 的 `"preload"` 设为 epoch 编号（如 `"03"`）即可从下一 epoch 继续。

### 评估 / 可视化

```powershell
tensorboard --logdir runs  # 浏览器打开 http://localhost:6006 查看 train_loss 曲线
```

训练过程中每个 epoch 结束会用 `greedy_decode` 打印 `SOURCE / TARGET / PREDICTED` 对照样例。

### 推理

推理入口为 `train.py` 的 `greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device)`：加载 `weights/tmodel_XX.pt` 的 `model_state_dict` 后，从 `[SOS]` 逐词 argmax 生成至 `[EOS]`。

---

## 双语支持：英→意（原版）与英→中（新增）

同一份代码**完整保留原英→意功能**，并新增英→中。`dataset.py` 与 `model.py` 完全未改动、训练/评估循环未改动；语言相关逻辑集中在 `config.py`（语言对开关）与 `train.py` 的分词器分支。

### 切换语言对

`config.py` 的「语言对开关」区域中，**两组配置只保留一组取消注释**：

```python
# ---- 【原版】英→意：opus_books + WordLevel 词表 ----
"lang_tgt": "it",
"dataset_path": "data/opus_books_en_it",
"model_filename": "tmodel_",
"experiment_name": "runs/tmodel",
# ---- 【新增】英→中：opus-100 + Byte-level BPE 词表 ----
"lang_tgt": "zh",
"dataset_path": "data/opus100_en_zh",
"model_filename": "tmodel_zh_",
"experiment_name": "runs/tmodel_zh",
```

两个方向的产物**独立命名、互不覆盖**：

| 产物 | 英→意（原版） | 英→中（新增） |
|---|---|---|
| checkpoint | `weights/tmodel_*.pt` | `weights/tmodel_zh_*.pt` |
| TensorBoard | `runs/tmodel` | `runs/tmodel_zh` |
| 词表 | `tokenizer_{en,it}.json`（WordLevel） | `tokenizer_{en,zh}_bpe.json`（BPE，`_bpe` 后缀） |

切回英→意后，已有词表与权重**原样复用**（`"preload"` 续训等行为与从前完全一致）。

### 关键设计点

1. **分词器分支**（`get_or_build_tokenizer`）：目标语言属于 `bpe_langs`（`zh`，无天然空格分隔）时，整个语言对（源+目标）用 Byte-level BPE（`ByteLevel` 预分词/解码，中文编解码无损，词表以 `_bpe` 后缀独立存放）；否则走**原封不动的** WordLevel+Whitespace 原逻辑。
2. **特殊符对齐**：两类分词器的 `[UNK]/[PAD]/[SOS]/[EOS]` 都固定为 `0/1/2/3`，`dataset.py` 的 `<sos>/<eos>/<pad>` 与 loss 的 `ignore_index` 对两条路径均成立（已实测对齐）。
3. **词表维度自适应**：`bulid_transformer` 的 `src/tgt_vocab_size` 取自 `tokenizer.get_vocab_size()`，Embedding 与 Projection 层自动匹配，无需手改任何维度。
4. **数据 schema 不变**：`Helsinki-NLP/opus-100` en-zh 与 `opus_books` 同为 `{'translation': {src, tgt}}` 结构，`get_ds`/`BillingualDataset` 读取逻辑零改动。

### 运行命令

```powershell
# 英→意（与从前完全一致，数据/词表均已就位）
python train.py

# 英→中：首次先导出语料（联网一次，落盘后训练全程离线）
#   国内无法直连 Hugging Face 时可先设镜像端点：set HF_ENDPOINT=https://hf-mirror.com
python export_dataset_en_zh.py
python train.py
```

如需单卡快速迭代，先把 `config.py` 的 `"max_samples"` 设为整数（如 `100000`）再导出；改动后需删除 `data/` 重新导出。

### 需要留意的配置参数

- **`vocab_size`（新增，默认 32768）**：BPE 词表上限，仅英→中方向使用；实际大小受语料规模与 `min_frequency=2` 限制，模型维度自动跟随，无需手改。
- **`seq_len`（350）**：opus-100 等网络语料含少量极端长句，超过 `seq_len` 的句对会在 `get_ds` 启动时自动过滤并打印数量（标准 MT 预处理），无需手动调整此值；若想保留更长的句子可上调（显存/耗时随之增加）。
- **续训**：英→意方向 `"preload"` 用法不变；英→中从零开始训练，`"preload"` 保持 `None`（英→意的 `tmodel_*.pt` 是另一套词表维度，不能用于中文）。

---

## 项目目录结构 (Project Structure)

```
transformer-from-scratch/
├── config.py            # 超参与路径配置（含双语开关：语言对/数据源/词表/权重命名/续训）
├── dataset.py           # BillingualDataset：三路张量构造 + padding/causal 掩码；causal_mask()（语言无关）
├── model.py             # 手写 Transformer 全部组件 + bulid_transformer 工厂函数（词表维度动态传入）
├── train.py             # 训练循环、分词器构建（双语分支：WordLevel 原逻辑 / Byte-level BPE）、greedy_decode、checkpoint
├── export_dataset_en_zh.py  # [新增] 一次性从 HF 导出英→中语料（save_to_disk，离线化，见踩坑 §3）
├── requirements.txt     # 锁版本依赖（含传递依赖，见踩坑 §2）
├── CODE_REVIEW.md       # 代码审查与排障全记录（bug 链 / 依赖 / 网络 / GPU）
├── README.md            # 本文档
├── assets/
│   └── train_loss_tensorboard.png   # 训练收敛曲线截图
├── data/opus_books_en_it/           # [生成·已忽略] 英→意离线数据集（load_from_disk 读取）
├── data/opus100_en_zh/              # [生成·已忽略] 英→中离线数据集（load_from_disk 读取）
├── weights/                         # [生成·已忽略] 每 epoch 的 checkpoint (*.pt)
├── runs/                            # [生成·已忽略] TensorBoard 日志
└── tokenizer_{en,it}.json / tokenizer_{en,zh}_bpe.json  # [生成·已忽略] 源/目标词表（旧 WordLevel / 新 BPE）
```

> `data/`、`weights/`、`runs/`、`tokenizer_*.json` 均为训练产物，已在 `.gitignore` 中排除，不入库。
