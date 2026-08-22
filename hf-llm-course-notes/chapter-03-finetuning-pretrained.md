# Chapter 3 ｜ Fine-tuning a Pretrained Model（微调预训练模型）

> **官方课程映射**：本笔记对应官方 **Chapter 3 "Fine-tuning a pretrained model"**（编号与官方一致），目录：`https://huggingface.co/learn/llm-course/chapter3/<节号>`。
>
> **运行环境约定**：单卡 ≤16GB 显存（BERT-base 全程约 3–5GB，CPU 也可跑通但慢）；`torch ≥ 2.x`、`transformers ≥ 4.46`（使用 `processing_class` 新参数）、`datasets ≥ 3.x`、`evaluate`、`accelerate`。
>
> **安装**：`pip install torch transformers datasets evaluate accelerate`

| 本笔记小节 | 官方课程小节 |
| --- | --- |
| §1 Introduction | chapter3/1 Introduction |
| §2 Processing the data（数据处理） | chapter3/2 Processing the data |
| §3 Fine-tuning with the Trainer API | chapter3/3 Fine-tuning a model with the Trainer API |
| §4 A full training loop（手写完整训练循环） | chapter3/4 A full training loop |
| §5 Understanding Learning Curves（学习曲线） | chapter3/5 Understanding Learning Curves |
| §6 Fine-tuning, Check!（章节总结） | chapter3/6 Fine-tuning, Check! |
| §7 End-of-chapter Certificate（认证考试） | chapter3/7 End-of-chapter Certificate |

---

## 0. 本章脉络总览（Micro-Loop 路线图）

微调（fine-tuning）回答的核心问题是：**一个在万亿级通用语料上预训练好的大模型 $\theta_{\text{pre}}$，如何被"拉"到某个具体下游任务上？** 本章把整条工程链路拆成五个闭环：数据怎么变成张量 → 高级 API 怎么一键训练 → 手写循环里到底发生了什么 → 如何扩展到多卡 → 如何用曲线诊断训练健康度。

```mermaid
flowchart LR
    A["原始文本数据集<br/>MRPC 句对 + 标签"] --> B["§2 数据处理<br/>tokenizer + map + collator"]
    B --> C["batch 张量<br/>input_ids / attention_mask /<br/>token_type_ids / labels"]
    C --> D["§3 Trainer API<br/>高层封装"]
    C --> E["§4 手写训练循环<br/>optimizer + scheduler"]
    E --> F["§4.5 Accelerate<br/>单卡 → 分布式零改动"]
    D --> G["§5 学习曲线诊断<br/>过拟合 / 欠拟合 / 不稳定"]
    E --> G
    G --> H["保存模型 / 上传 Hub<br/>Chapter 4 内容"]
```

**微调的总数学框架**（后续所有小节都是它的展开）：给定带标注数据集

$$
\mathcal{D} = \big\{(x_i^{(1)},\ x_i^{(2)},\ y_i)\big\}_{i=1}^{N}, \qquad x^{(j)} \in \Sigma^{*}\ \text{（自然语言句子）},\quad y_i \in \{0, 1, \dots, C-1\}
$$

其中 $N$ 为样本数（MRPC 训练集 $N_{train}=3668$）、$C$ 为类别数（MRPC $C=2$）。微调即在预训练初始化 $\theta_0 = \theta_{\text{pre}}$ 附近求解经验风险最小化：

$$
\theta^{*} = \arg\min_{\theta}\ \frac{1}{N}\sum_{i=1}^{N} \ell\big(f_{\theta}(x_i^{(1)}, x_i^{(2)}),\ y_i\big)
$$

其中 $\ell$ 为交叉熵损失，$f_\theta$ = 「Transformer 编码器 + 任务头」。维度说明：$\theta \in \mathbb{R}^{|\theta|}$ 为全部参数（BERT-base $|\theta| \approx 1.1 \times 10^{8}$）；每个样本经模型映射为 logits $z_i \in \mathbb{R}^{C}$。

与预训练的区别只在**目标函数与数据**：预训练用自监督目标（MLM/NSP）在无标注海量语料上学通用表示；微调用有监督目标在小标注集上把表示"特化"，因此学习率要小（典型 $10^{-5}$ 量级，比预训练低约 3 个数量级），否则会摧毁预训练知识（灾难性遗忘）。

---

## §1 Introduction（引言）

### 1.1 理论：为什么微调可行、以及最小训练单元

**Why**：Transformer 预训练模型参数量从百万到百亿级，从零训练成本极高；而语言理解能力（句法、语义、共指）在预训练中已经习得，下游任务只需要"最后一厘米"的任务特化。微调把 $\theta$ 的初值设为 $\theta_{\text{pre}}$，只需少量梯度步即可收敛。

**What**：一次最小的微调迭代 = 取一个 batch → 前向得到 logits → 与标签算交叉熵 → 反向传播 → 优化器走一步。这正是官方课程给出的"一个 batch 训练分类器"示例，也是后面 Trainer / 手写循环的最小内核。

### 1.2 数学：mini-batch 梯度下降更新

实际求解用随机梯度下降（SGD）的 mini-batch 变体。设第 $t$ 步抽到 batch $\mathcal{B}_t \subset \{1,\dots,N\}$，batch 损失为

$$
\mathcal{L}_{\mathcal{B}_t}(\theta) = \frac{1}{|\mathcal{B}_t|}\sum_{i \in \mathcal{B}_t} \ell\big(f_{\theta}(x_i^{(1)}, x_i^{(2)}),\ y_i\big)
$$

参数更新为

$$
\theta_{t+1} = \theta_t - \eta_t\, \nabla_{\theta} \mathcal{L}_{\mathcal{B}_t}(\theta_t)
$$

维度说明：$\nabla_\theta \mathcal{L}_{\mathcal{B}_t} \in \mathbb{R}^{|\theta|}$ 与参数同形；$\eta_t \in \mathbb{R}_{+}$ 为第 $t$ 步学习率（本章默认 $\eta_0 = 5 \times 10^{-5}$）；$|\mathcal{B}_t|$ 即 batch size（课程示例取 8）。取平均（而非求和）使梯度量级与 batch size 无关——这也是梯度累积时"loss 除以 K"的根源（见 §3.3）。

### 1.3 代码：一个 batch 的完整微调（逐行对应上式）

```python
import torch
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 与 Chapter 1 相同的加载方式
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
# BERT 主干 + 随机初始化的 2 分类头（num_labels 默认=2）
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

sequences = [
    "I've been waiting for a HuggingFace course my whole life.",
    "This course is amazing!",
]
# 分词：原始句子 → input_ids ∈ Z^{B×L*}, attention_mask ∈ {0,1}^{B×L*}
# 其中 B=2，L* = batch 内最长序列长度（动态决定）
batch = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt")

# 新增：标签 y ∈ Z^B（对应 CE 损失中的 y_i）
batch["labels"] = torch.tensor([1, 1])

optimizer = AdamW(model.parameters())
loss = model(**batch).loss   # 对应 L_B = (1/|B|) Σ_i CE(z_i, y_i)，标量 ∈ R
loss.backward()              # 反向传播：计算 ∇_θ L_B ∈ R^{|θ|}
optimizer.step()             # 对应 θ ← θ − η·∇_θ L_B
```

### 1.4 图解：一个 batch 的数据流与张量形状

```mermaid
flowchart LR
    S["2 条原始句子"] --> T["tokenizer<br/>padding=True, truncation=True"]
    T --> X["input_ids ∈ Z^{2×L*}"]
    T --> M["attention_mask ∈ {0,1}^{2×L*}"]
    X --> F["BERT 编码器<br/>12 层 Transformer"]
    M --> F
    F --> H["H ∈ R^{2×L*×768}"]
    H --> CLS["取 [CLS]: h = H[:,0,:] ∈ R^{2×768}"]
    CLS --> Z["分类头: logits z ∈ R^{2×2}"]
    Y["labels y ∈ Z^2"] --> L["交叉熵 loss ∈ R（标量）"]
    Z --> L
    L --> BW["loss.backward()<br/>得 ∇_θ L"]
    BW --> OPT["optimizer.step()<br/>θ ← θ − η∇_θ L"]
```

### 1.5 工程坑点

> [!WARNING]
> **两句话训练不会有好结果**：该示例只是"最小可运行单元"，真实微调必须上完整数据集（本章用 MRPC）。只喂 1 个 batch 的模型等价于过拟合这 2 个样本。

> [!TIP]
> **学习率量级是微调第一超参**：预训练常用 $\eta \sim 10^{-4} \text{–} 10^{-3}$，微调必须降到 $10^{-5} \text{–} 5\times10^{-5}$。过大 → 预训练知识被冲掉（灾难性遗忘）；过小 → 3 个 epoch 学不动。

---

## §2 Processing the data（数据处理）

本节回答：**原始文本如何变成模型可吃的定形张量？** 链路为 `load_dataset → tokenize(句对) → map(batched) → DataCollatorWithPadding(动态填充)`。

### 2.1 Loading a dataset from the Hub（从 Hub 加载数据集）

#### 理论：数据集的形式化与 MRPC

微调数据集在 Hub 上与模型同等公民。本节使用 **MRPC（Microsoft Research Paraphrase Corpus）**（Dolan & Brockett, 2005）：5,801 个句对，标注是否为释义（同义改写）。选它的原因：小（3,668/408/1,725 的划分），单卡几分钟跑完，且是 **GLUE benchmark** 的 10 个任务之一。

形式化地，数据集是带类型 schema 的表：

$$
\mathcal{D}_{split} = \{(x_i^{(1)}, x_i^{(2)}, y_i, \text{idx}_i)\}_{i=1}^{N_{split}}, \qquad
N_{train}=3668,\ N_{val}=408,\ N_{test}=1725
$$

标签是 `ClassLabel` 类型，即存在双射 $\phi: \{0,1\} \to \{\texttt{not\_equivalent}, \texttt{equivalent}\}$，$\phi(0)=\texttt{not\_equivalent}$，$\phi(1)=\texttt{equivalent}$。

#### 代码：加载与检视

```python
from datasets import load_dataset

# glue 是数据集名，"mrpc" 是 config（GLUE 10 个子任务之一）
raw_datasets = load_dataset("glue", "mrpc")
raw_datasets
# DatasetDict({
#     train:      Dataset(features: ['sentence1','sentence2','label','idx'], num_rows: 3668)
#     validation: Dataset(features: ['sentence1','sentence2','label','idx'], num_rows: 408)
#     test:       Dataset(features: ['sentence1','sentence2','label','idx'], num_rows: 1725)
# })

raw_train_dataset = raw_datasets["train"]
raw_train_dataset[0]
# {'idx': 0, 'label': 1, 'sentence1': 'Amrozi accused his brother ...', 'sentence2': '...'}

raw_train_dataset.features
# label 列是 ClassLabel(num_classes=2, names=['not_equivalent', 'equivalent'])
```

#### 图解：DatasetDict 三层结构

```mermaid
flowchart TB
    DD["load_dataset('glue', 'mrpc')<br/>→ DatasetDict"] --> TR["train: N=3668"]
    DD --> VA["validation: N=408"]
    DD --> TE["test: N=1725（标签不公开，需提交 GLUE 评测）"]
    TR --> COLS["列：sentence1 / sentence2（str）<br/>label（ClassLabel ∈ {0,1}）/ idx（int32）"]
```

#### 工程坑点

> [!NOTE]
> **缓存机制**：数据集默认缓存在 `~/.cache/huggingface/datasets`，可用环境变量 `HF_HOME` 统一改位置。重复 `load_dataset` 直接命中缓存，不会重复下载。

> [!WARNING]
> **新版 `datasets`（≥3.0）的加载行为**：GLUE 等官方数据集已转成 parquet 格式，可直接加载；但某些社区数据集仍是脚本式（加载需要显式 `trust_remote_code=True`）。加载陌生数据集前先看清来源。

### 2.2 Preprocessing a dataset（句对预处理与 token_type_ids）

#### 理论：为什么必须"成对"分词？

Paraphrase 判定是**句对任务**：模型必须同时看到两句话并建模其关系。若把两句各自独立分词再拼接，会丢失 BERT 期望的句对结构。BERT 预训练时有一个专门面向句对的目标——**下一句预测（NSP, Next Sentence Prediction）**：给模型句对（其中 50% 的 B 句确实跟随 A 句，50% 来自不同文档），让它预测 B 是否是 A 的下一句。正因如此，BERT 的输入约定了特殊的句对格式与**段落标识 `token_type_ids`**。

#### 数学：句对编码的严格定义

设两句 $a = (a_1,\dots,a_m)$、$b = (b_1,\dots,b_n)$（分词后长度 $m, n$），词表映射 $\tau: \Sigma^* \to \{0,1,\dots,V-1\}$（BERT-uncased $V=30522$，最大长度 $L_{max}=512$）。句对的 input_ids 为

$$
\mathbf{t} = \big([\texttt{CLS}],\ \tau(a_1), \dots, \tau(a_m),\ [\texttt{SEP}],\ \tau(b_1), \dots, \tau(b_n),\ [\texttt{SEP}]\big) \in \mathbb{Z}^{m+n+3}
$$

token_type_ids 是以第一个 `[SEP]` 位置 $p_{\texttt{SEP}}^{(1)} = m+1$ 为界的指示向量：

$$
s_j = \begin{cases} 0, & j \le p_{\texttt{SEP}}^{(1)} \quad (\text{第一句段：[CLS]}~a~\text{[SEP]}) \\ 1, & j > p_{\texttt{SEP}}^{(1)} \quad (\text{第二句段：} b~\text{[SEP]}) \end{cases}, \qquad \mathbf{s} \in \{0,1\}^{m+n+3}
$$

attention_mask 对真实 token 恒为 1：$\mathbf{m} \in \{0,1\}^{m+n+3}$（padding 出现后才有 0，见 §2.4）。

#### 代码：句对分词与解码验证

```python
from transformers import AutoTokenizer

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# 传入两个字符串 → 自动构造 [CLS] A [SEP] B [SEP] 结构
inputs = tokenizer("This is the first sentence.", "This is the second one.")
# inputs['input_ids']      ∈ Z^15
# inputs['token_type_ids'] ∈ {0,1}^15
# inputs['attention_mask'] ∈ {0,1}^15

# 解码验证结构
tokenizer.convert_ids_to_tokens(inputs["input_ids"])
# ['[CLS]', 'this', 'is', 'the', 'first', 'sentence', '.', '[SEP]',
#  'this', 'is', 'the', 'second', 'one', '.', '[SEP]']
# token_type_ids 对齐：
# [   0,     0,     0,    0,      0,       0,        0,     0,
#      1,     1,     1,    1,      1,       1,        1   ]
```

#### 图解：句对 → 三组向量的构造过程

```mermaid
flowchart LR
    A["sentence1<br/>'This is the first sentence.'"] --> T["BERT tokenizer<br/>τ(·) + 特殊符号注入"]
    B["sentence2<br/>'This is the second one.'"] --> T
    T --> IDS["input_ids ∈ Z^15<br/>[CLS] this is ... . [SEP] this ... one . [SEP]"]
    T --> TT["token_type_ids ∈ {0,1}^15<br/>0 0 0 0 0 0 0 0 | 1 1 1 1 1 1 1"]
    T --> AM["attention_mask ∈ {0,1}^15<br/>全 1（此例无 padding）"]
```

#### 工程坑点

> [!NOTE]
> **不是所有模型都有 `token_type_ids`**：DistilBERT、RoBERTa 等不返回也不消费它。判断原则：**同一个 checkpoint 同时加载 tokenizer 和模型**就一定匹配——tokenizer 知道该给自己的模型喂什么。

> [!TIP]
> **NSP 的遗产**：正因为 BERT 预训练见过句对目标，它对 MRPC/QNLI 这类句对任务"先天友好"。这也解释了为何句对任务首选 BERT 系编码器。

### 2.3 用 `Dataset.map()` + `batched=True` 做向量化预处理

#### 理论：为什么不直接对全量数据一次性分词？

最朴素的写法是：

```python
tokenized_dataset = tokenizer(
    raw_datasets["train"]["sentence1"],
    raw_datasets["train"]["sentence2"],
    padding=True, truncation=True,
)
```

它能跑，但有两个致命缺点：(1) 返回纯 Python 嵌套列表，脱离 `datasets` 的 Arrow 列式存储生态；(2) **必须把整个数据集装进内存**。`datasets` 库的数据以 Apache Arrow 文件驻留磁盘、按需 mmap，`map()` 保留了这个性质：惰性、可缓存、可多进程。

#### 数学：map 的语义

`map` 对数据集逐元素施加函数 $g$：

$$
\mathcal{D}' = \{\, \text{row}_i \cup g(\text{row}_i) \,\}_{i=1}^{N}, \qquad g(\text{row}_i) = \{\texttt{input\_ids}, \texttt{attention\_mask}, \texttt{token\_type\_ids}\}
$$

即**新增三列**而不删除原列（除非显式指定）。`batched=True` 时 $g$ 每次接收 $b$ 行（默认 $b=1000$），一次调用处理一批——底层 Rust 快速分词器多线程并行，比逐条循环快 1–2 个数量级。

#### 代码：定义分词函数并批量 map

```python
def tokenize_function(example):
    # example 可能是单条（dict of str）或一批（dict of list）
    # 返回的新列将被 map 自动添加到数据集
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)
    # 注意：此处故意【不传 padding】→ 交给 §2.4 的动态填充

tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
# DatasetDict 每个 split 新增列：
# ['attention_mask', 'input_ids', 'token_type_ids']（原 sentence1/2/label/idx 保留）
```

#### 图解：map 的磁盘友好数据流

```mermaid
flowchart TB
    R["raw_datasets（Arrow 文件，驻留磁盘）"] -->|"map(batched=True)"| F["每次读入 b=1000 行的批"]
    F --> TK["fast tokenizer（Rust 多线程）<br/>τ(sentence1, sentence2)"]
    TK --> N["返回 dict：input_ids /<br/>attention_mask / token_type_ids"]
    N --> W["写入新的 Arrow 缓存文件"]
    W --> O["后续读取按需 mmap，<br/>全量数据不占满内存"]
```

#### 工程坑点

> [!TIP]
> **为什么 `map` 里不顺手 `padding=True`？** 把全部样本填充到全数据集最大长度会产生海量无意义 PAD：注意力代价是 $O(L^2)$，PAD 位置白白烧算力。正确做法是**推迟到组 batch 时按批内最长填充**（§2.4）。

> [!NOTE]
> **`num_proc` vs Rust 线程**：fast tokenizer 内部已多线程，再开 `num_proc` 收益不大；但若你的预处理函数里有重的纯 Python 逻辑（或用了 slow tokenizer），`num_proc=4` 能显著提速。

### 2.4 Dynamic padding（动态填充）与 DataCollator

#### 理论：把样本"拼"成批的 collate 函数

把变长样本组成一个张量批，需要 **collate 函数**（`DataLoader` 的 `collate_fn` 参数）。默认 collate 只会递归堆叠同尺寸张量——对变长序列会失败。我们需要一个会"先填充再堆叠"的 collator，且填充目标长度取**批内最长**（动态填充），而非全数据集最长或模型上限 512。

#### 数学：填充算子与批张量形状

设批 $\mathcal{B}$ 内样本长度 $\ell_1, \dots, \ell_B$，动态填充目标长度

$$
L^{*} = \max_{i \in \mathcal{B}}\ \ell_i
$$

填充算子对第 $i$ 条序列：

$$
\tilde{t}_{i,j} = \begin{cases} t_{i,j}, & j \le \ell_i \\ t_{\texttt{PAD}}, & \ell_i < j \le L^{*} \end{cases}, \qquad
\tilde{m}_{i,j} = \mathbb{1}\,[\, j \le \ell_i \,]
$$

得到批张量：

$$
\mathbf{X} \in \mathbb{Z}^{B \times L^{*}}\ (\texttt{input\_ids}), \quad
\mathbf{M} \in \{0,1\}^{B \times L^{*}}\ (\texttt{attention\_mask}), \quad
\mathbf{S} \in \{0,1\}^{B \times L^{*}}\ (\texttt{token\_type\_ids}), \quad
\mathbf{y} \in \mathbb{Z}^{B}\ (\texttt{labels})
$$

`attention_mask` 让自注意力忽略 PAD 位置（对应 Chapter 1 中 mask 屏蔽机制）。节省比例：相比静态填充到全数据集最大长度 $L_{max}$，动态填充的注意力计算量约为 $\left(L^{*}/L_{max}\right)^2$ 倍（对长度平方敏感）。

#### 代码：DataCollatorWithPadding 实测形状

```python
from transformers import DataCollatorWithPadding

# tokenizer 告诉它：用什么 pad token、左填充还是右填充
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

samples = tokenized_datasets["train"][:8]
samples = {k: v for k, v in samples.items()
           if k not in ["idx", "sentence1", "sentence2"]}  # 字符串列不能转张量
[len(x) for x in samples["input_ids"]]
# [50, 59, 47, 67, 59, 50, 62, 32] —— 长度不一

batch = data_collator(samples)
{k: v.shape for k, v in batch.items()}
# {'attention_mask': torch.Size([8, 67]),  ← L* = max(50,...,32) = 67
#  'input_ids':      torch.Size([8, 67]),
#  'token_type_ids': torch.Size([8, 67]),
#  'labels':         torch.Size([8])}      ← labels 每样本一个标量，无需填充
```

#### 图解：动态填充的形状演化

```mermaid
flowchart LR
    subgraph BEFORE ["collate 之前：变长样本"]
        S1["ℓ=50"]
        S2["ℓ=59"]
        S3["ℓ=47"]
        S4["ℓ=67"]
        S5["... 最短 ℓ=32"]
    end
    BEFORE --> C["DataCollatorWithPadding<br/>L* = max ℓ_i = 67"]
    C --> O["input_ids ∈ Z^{8×67}<br/>attention_mask ∈ {0,1}^{8×67}<br/>（PAD 位置 mask=0）<br/>labels ∈ Z^8"]
```

#### 工程坑点

> [!WARNING]
> **TPU 不喜欢动态形状**：TPU 编译图偏好固定形状，动态填充会触发反复重编译。上 TPU 时改用 `tokenizer(padding="max_length", max_length=128)` 静态填充。GPU 单卡则放心用动态填充。

> [!NOTE]
> **padding side**：BERT 系编码器默认右填充；**decoder-only 模型做生成时必须左填充**，否则生成起点被 PAD 隔断。collator 从 `tokenizer.padding_side` 自动继承，换模型时留意。

### 2.5 Section Quiz（参考作答）

1. **`map(batched=True)` 的主要优势？** 一次把上千条交给 Rust 快速分词器多线程处理，省去 Python 逐条循环开销，比逐条快 10–100 倍。
2. **为什么用动态填充而不是填充到数据集最大长度？** 只补到批内最长，大幅减少无意义 PAD，注意力计算量按长度平方下降，训练提速省显存。
3. **`token_type_ids` 是什么？** 句段标识：第一句（含 `[CLS]` 与第一个 `[SEP]`）为 0，第二句为 1；源自 BERT 的 NSP 预训练目标。
4. **`load_dataset('glue', 'mrpc')` 第二个参数是什么？** 数据集 config（子集）名，指定 GLUE 十个子任务中的哪一个。
5. **训练前为什么要删掉 `sentence1`、`sentence2`？** 字符串列无法转成张量；且模型 `forward` 只接受 `input_ids/attention_mask/token_type_ids/labels`，多余列轻则被忽略、重则报错。

---

## §3 Fine-tuning a model with the Trainer API（高层 API 微调）

`Trainer` 把训练循环的全部工程细节（优化器、调度、日志、检查点、评估、分布式）封装成一个类。数据预处理完成后，只剩三步：**定超参 → 建模型 → 组装训练**。

### 3.1 Training：分类头的数学与五件套组装

#### 理论：Trainer 在替你做什么

`Trainer.train()` 内部就是 §1 那个五步循环的工业级版本：每 `logging_steps`（默认 500）报告一次训练损失，自动做梯度裁剪（`max_grad_norm=1.0`），按 `save_steps` 落盘 checkpoint。你要做的只是把五件套（超参、模型、训练集、验证集、collator+tokenizer）交给它。

#### 数学：分类头与交叉熵

编码器输出（Chapter 1 的双向 Transformer 堆叠）：

$$
\mathbf{H} = \mathrm{Encoder}(\mathbf{X}, \mathbf{M}, \mathbf{S}) \in \mathbb{R}^{B \times L^{*} \times d}
$$

（BERT-base：$d = 768$，12 层。）分类头取 `[CLS]` 位置的表示，过 dropout 后线性投影：

$$
\mathbf{h} = \mathbf{H}[:, 0, :] \in \mathbb{R}^{B \times d}, \qquad
\mathbf{z} = \mathrm{Dropout}(\mathbf{h})\, W^{\top} + b, \quad W \in \mathbb{R}^{C \times d},\ b \in \mathbb{R}^{C}
$$

得到 logits $\mathbf{z} \in \mathbb{R}^{B \times C}$。softmax 概率与交叉熵损失：

$$
\hat{p}_{i,c} = \frac{e^{z_{i,c}}}{\sum_{c'=1}^{C} e^{z_{i,c'}}}, \qquad
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log \hat{p}_{i, y_i}
$$

维度说明：$\hat{\mathbf{P}} \in (0,1)^{B \times C}$，每行之和为 1；$\mathcal{L} \in \mathbb{R}$ 为标量。只要传入了 `labels`，所有 🤗 模型的输出对象都自带这个 `.loss`。

**为什么加载模型时有一堆警告？** BERT 没有在"句对分类"上预训练过：预训练头（MLM/NSP）权重被丢弃（"Some weights of the model checkpoint were not used"），新分类头随机初始化（"Some weights were newly initialized"）。警告的最后一句"you should train this model"正是本章要做的事。

#### 代码：组装 Trainer 并训练

```python
from transformers import TrainingArguments, AutoModelForSequenceClassification, Trainer

# 1) 超参容器：唯一必填项是输出目录（存模型与 checkpoint）
training_args = TrainingArguments("test-trainer")
# 如需边训边上传 Hub：TrainingArguments("test-trainer", push_to_hub=True)

# 2) 模型：BERT 主干 + 随机初始化的 2 分类头（警告属正常现象）
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)

# 3) 五件套组装。processing_class 为新式参数（替代已废弃的 tokenizer=）
trainer = Trainer(
    model,
    training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
)
# 注：传入 processing_class 后，默认 collator 就是 DataCollatorWithPadding，
# data_collator 一行可省略；此处显式写出是为了展示管线。

# 4) 开训：每 500 步报告一次训练 loss（不评估、不报指标——见 3.2）
trainer.train()
```

#### 图解：Trainer 的组件关系

```mermaid
flowchart TB
    subgraph IN ["五件套输入"]
        M["model（编码器+分类头）"]
        A["TrainingArguments<br/>lr / epochs / batch_size ..."]
        TD["train_dataset"]
        ED["eval_dataset"]
        DC["data_collator +<br/>processing_class（tokenizer）"]
        CM["compute_metrics（可选）"]
    end
    M --> TR["Trainer"]
    A --> TR
    TD --> TR
    ED --> TR
    DC --> TR
    CM --> TR
    TR --> LOOP["train(): forward → CE loss →<br/>AdamW → linear 调度 → 梯度裁剪"]
    TR --> EVAL["evaluate(): 评估循环 +<br/>compute_metrics"]
    TR --> SAVE["checkpoint 保存 / push_to_hub"]
```

#### 工程坑点：Trainer 默认超参速查表（面试常考）

| 参数 | 默认值 | 备注 |
| --- | --- | --- |
| `learning_rate` | `5e-5` | 微调典型区间 1e-5 ~ 5e-5 |
| `num_train_epochs` | `3` | |
| `per_device_train_batch_size` | `8` | |
| `weight_decay` | **`0.0`** | ⚠️ 与 `torch.optim.AdamW` 默认 `0.01` 不同！ |
| `lr_scheduler_type` | `"linear"` | 数学形式见 §4.2 |
| `warmup_steps` / `warmup_ratio` | `0` | 实践中常设总步数的 6%~10% |
| `eval_strategy` | `"no"` | ⚠️ 不设置 = 完全不做验证 |
| `logging_steps` | `500` | |
| `max_grad_norm` | `1.0` | ⚠️ Trainer 默认裁剪梯度；手写循环要自己加 |
| `fp16` / `bf16` | `False` | |
| `adam_beta1 / beta2 / epsilon` | `0.9 / 0.999 / 1e-8` | |

### 3.2 Evaluation：从 logits 到 Accuracy / F1

#### 理论

`train()` 只报 loss——数字不直观。要得到有意义的评估：(1) 通过 `eval_strategy` 告诉 Trainer 何时评估（`"steps"` + `eval_steps` 或 `"epoch"`）；(2) 提供 `compute_metrics()` 函数，把 `EvalPrediction`（`predictions` 与 `label_ids` 两个字段的命名元组）映射成 `{指标名: 浮点值}` 字典。

#### 数学：决策规则与两个指标

argmax 决策：

$$
\hat{y}_i = \arg\max_{c \in \{1,\dots,C\}} z_{i,c}
$$

准确率（验证集 $N = 408$）：

$$
\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\,[\hat{y}_i = y_i] \in [0,1]
$$

F1 基于混淆矩阵计数 $TP, FP, FN$（以 `equivalent`=1 为正类）：

$$
P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R}
$$

维度说明：logits $\mathbf{Z} \in \mathbb{R}^{N \times C} = \mathbb{R}^{408 \times 2}$；$\hat{\mathbf{y}}, \mathbf{y} \in \mathbb{Z}^{N} = \mathbb{Z}^{408}$。

#### 代码：predict → argmax → evaluate

```python
# 一次性拿验证集预测（返回 predictions / label_ids / metrics 三元组）
predictions = trainer.predict(tokenized_datasets["validation"])
print(predictions.predictions.shape, predictions.label_ids.shape)
# (408, 2) (408,)  ← logits ∈ R^{408×2}，labels ∈ Z^{408}

import numpy as np
preds = np.argmax(predictions.predictions, axis=-1)  # ŷ = argmax_c z_c ∈ Z^{408}

import evaluate
metric = evaluate.load("glue", "mrpc")   # 与数据集配套的官方指标实现
metric.compute(predictions=preds, references=predictions.label_ids)
# {'accuracy': 0.8578..., 'f1': 0.8996...}

# —— 封装成 compute_metrics 并挂回 Trainer ——
def compute_metrics(eval_preds):
    metric = evaluate.load("glue", "mrpc")
    logits, labels = eval_preds        # logits ∈ R^{N×2}, labels ∈ Z^N
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

training_args = TrainingArguments("test-trainer", eval_strategy="epoch")
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
trainer = Trainer(
    model, training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)
trainer.train()   # 每个 epoch 末报告验证 loss + accuracy + F1
```

注意这里**新建了 `TrainingArguments` 和 `model`**——否则只是在续训上一轮已训过的模型，而不是全新实验。

#### 图解：评估指标计算流

```mermaid
flowchart LR
    P["trainer.predict(validation)"] --> LG["logits ∈ R^{408×2}"]
    P --> LB["label_ids ∈ Z^{408}"]
    LG --> AX["np.argmax(axis=-1)<br/>ŷ ∈ Z^{408}"]
    AX --> EV["evaluate.load('glue','mrpc')<br/>.compute()"]
    LB --> EV
    EV --> R["{'accuracy': 0.858,<br/>'f1': 0.900}"]
```

#### 工程坑点

> [!NOTE]
> **结果有浮动是正常的**：分类头随机初始化 + 数据洗牌 → 每次运行 ±0.5% 属正常。BERT 论文报告 base 模型在 MRPC 上 F1≈88.9，我们 ~90 与之同档。（官方课程此处原文写 "we are currently using the cased model"，与代码中 `bert-base-uncased` 不符，属课程笔误，以代码为准。）

> [!TIP]
> **类别不均衡时别看 accuracy**：MRPC 正类占约 66%，全猜正类也能拿 66% acc；GLUE 官方用 F1 正是为此。换到自己的数据集，先统计标签分布再选指标。

### 3.3 Advanced Training Features：混合精度 / 梯度累积 / 调度器

#### 理论与数学：三大效率开关

**(a) 混合精度（fp16）**：前向/反向用半精度，激活显存约减半、Tensor Core 提速。核心风险是梯度下溢（fp16 最小正规数约 $6 \times 10^{-8}$），解法是**损失缩放**：

$$
\tilde{\mathcal{L}} = s \cdot \mathcal{L}, \quad \tilde{g} = \nabla_\theta \tilde{\mathcal{L}} = s\, g, \qquad \hat{g} = \tilde{g}\,/\,s \ \text{（optimizer.step 前反缩放）}
$$

其中 $s$ 为动态缩放因子（检测到 inf/NaN 就跳过该步并调小 $s$）。bf16 的指数位与 fp32 相同、动态范围够大，**无需损失缩放**——Ampere 架构（A100 / 3090 / 4090）及以上首选 `bf16=True`。

**(b) 梯度累积**：显存装不下大 batch 时，累积 $K$ 个 micro-batch 的梯度再走一步。由梯度算子的线性性：

$$
\nabla_\theta \left( \frac{1}{K}\sum_{k=1}^{K} \mathcal{L}_{\mathcal{B}_k} \right) = \frac{1}{K}\sum_{k=1}^{K} \nabla_\theta \mathcal{L}_{\mathcal{B}_k}
$$

即"累积 K 次除以 K 的 loss 的梯度" 与 "在并集大 batch 上求梯度" 完全相等。有效批大小：

$$
B_{\text{eff}} = B_{\text{device}} \times K \times N_{\text{GPU}}
$$

维度说明：各 $\nabla_\theta \mathcal{L}_{\mathcal{B}_k} \in \mathbb{R}^{|\theta|}$；Trainer 内部自动完成除以 $K$。

**(c) 学习率调度**：线性衰减（Trainer 默认）：

$$
\eta_t = \eta_{\max} \cdot \max\left(0,\ 1 - \frac{t - T_w}{T_{\text{total}} - T_w}\right)
$$

余弦退火（`lr_scheduler_type="cosine"`）：

$$
\eta_t = \eta_{\min} + \frac{\eta_{\max} - \eta_{\min}}{2}\left[1 + \cos\left(\pi \cdot \frac{t - T_w}{T_{\text{total}} - T_w}\right)\right]
$$

其中 $T_w$ 为 warmup 步数（默认 0），$T_{\text{total}}$ 为总训练步数，$\eta_t \in \mathbb{R}_{+}$。

#### 代码：三个开关各一行

```python
# (a) 混合精度：一行开启
training_args = TrainingArguments("test-trainer", eval_strategy="epoch",
                                  fp16=True)   # Ampere+ 更推荐 bf16=True

# (b) 梯度累积：显存只够 batch=4，累积 4 步 ≈ batch=16
training_args = TrainingArguments(
    "test-trainer", eval_strategy="epoch",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,   # B_eff = 4 × 4 × 1(GPU) = 16
)

# (c) 调度器：默认 linear，可换 cosine
training_args = TrainingArguments(
    "test-trainer", eval_strategy="epoch",
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
)
```

#### 图解：梯度累积时间线（K=4）

```mermaid
flowchart LR
    B1["micro-batch 1<br/>loss/4 → backward"] --> ACC[".grad 原地累加"]
    B2["micro-batch 2<br/>loss/4 → backward"] --> ACC
    B3["micro-batch 3<br/>loss/4 → backward"] --> ACC
    B4["micro-batch 4<br/>loss/4 → backward"] --> ACC
    ACC --> STEP["optimizer.step()<br/>等效 batch_size=16 的一次更新"]
    STEP --> ZERO["zero_grad()"]
```

#### 工程坑点

> [!WARNING]
> **手写梯度累积必须自己除以 K**：`loss = loss / K` 再 `backward()`，否则等效把学习率放大了 K 倍。Trainer 自动处理；§4 手写循环若不除就错。

> [!CAUTION]
> **fp16 训练出现 loss = inf / NaN**：多为数值溢出。动态损失缩放会自动丢弃该步并调小 $s$；若持续出现，换 `bf16=True` 或降学习率。

> [!NOTE]
> Trainer 在多 GPU / TPU 上开箱即用（分布式细节见 §4.5 与官方 Chapter 10）。

### 3.4 Section Quiz（参考作答）

1. **`processing_class` 的作用？** 告诉 Trainer 用哪个 tokenizer/processor（保存 checkpoint、填充默认行为等），是替代已废弃 `tokenizer=` 的新参数。
2. **哪个参数控制评估频率？** `eval_strategy`（`"epoch"` 或 `"steps"` + `eval_steps`）。
3. **`fp16=True` 开启什么？** fp16 混合精度训练：激活显存约减半、Tensor Core 加速，配合损失缩放防梯度下溢。
4. **`compute_metrics` 的角色？** 把 `EvalPrediction`（logits + labels）换算成指标字典；不提供则评估只报 loss。
5. **不给 `eval_dataset` 会怎样？** 无法做任何验证评估，只能盯训练 loss——盲训。
6. **什么是梯度累积、如何开启？** K 个 micro-batch 攒梯度再 step 一次，等效大批训练；`gradient_accumulation_steps=K`。

---

## §4 A full training loop（手写完整训练循环）

`Trainer` 替你做的事，现在一件件拆开。前提：已完成 §2 的数据处理（以下代码沿用其产出）。

### 4.1 Prepare for training：三步后处理 + DataLoader

#### 理论：Trainer 偷偷替你做的三件事

在把数据集喂给 `DataLoader` 之前需要：(1) 删除模型不消费的列（`sentence1/sentence2/idx`）；(2) 把列名 `label` 改成 `labels`——这是模型 `forward` 签名的要求；(3) 设置返回格式为 PyTorch 张量（默认是 Python list）。

#### 代码：后处理、建 DataLoader、形状体检

```python
tokenized_datasets = tokenized_datasets.remove_columns(["sentence1", "sentence2", "idx"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")  # forward 要的名字
tokenized_datasets.set_format("torch")      # 取值返回 torch.Tensor 而非 list
tokenized_datasets["train"].column_names
# ["attention_mask", "input_ids", "labels", "token_type_ids"]

from torch.utils.data import DataLoader

train_dataloader = DataLoader(
    tokenized_datasets["train"], shuffle=True, batch_size=8, collate_fn=data_collator
)
eval_dataloader = DataLoader(
    tokenized_datasets["validation"], batch_size=8, collate_fn=data_collator
)

# 形状体检：取一个 batch
for batch in train_dataloader:
    break
{k: v.shape for k, v in batch.items()}
# {'attention_mask': torch.Size([8, 65]), 'input_ids': torch.Size([8, 65]),
#  'labels': torch.Size([8]), 'token_type_ids': torch.Size([8, 65])}
# （shuffle=True + 动态填充，你看到的数字会略有不同）

# 模型体检：传 labels 自动得到 loss
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
outputs = model(**batch)
print(outputs.loss, outputs.logits.shape)
# tensor(0.5441, grad_fn=...) torch.Size([8, 2])
```

维度说明：每个批为 $\mathbf{X} \in \mathbb{Z}^{8 \times L^{*}}$、$\mathbf{y} \in \mathbb{Z}^{8}$；logits $\mathbf{z} \in \mathbb{R}^{8 \times 2}$。随机初始化的二分类头输出近似均匀分布，理论初始损失为 $\ln 2 \approx 0.693$——可作为"模型确实从零开始"的健全性检查（示例的 0.5441 因随机种子略低）。

#### 图解：从数据集到批张量

```mermaid
flowchart LR
    DS["tokenized_datasets（Arrow）<br/>remove_columns → rename_column<br/>→ set_format('torch')"] --> DL["DataLoader<br/>batch_size=8, shuffle=True,<br/>collate_fn=DataCollatorWithPadding"]
    DL --> B["batch dict：<br/>input_ids ∈ Z^{8×L*}<br/>attention_mask ∈ {0,1}^{8×L*}<br/>token_type_ids ∈ {0,1}^{8×L*}<br/>labels ∈ Z^8"]
```

#### 工程坑点

> [!NOTE]
> **洗牌只给训练集**：验证/测试集不打乱，保证评估可复现。需要严格复现实验时固定 `torch.manual_seed()` 并给 DataLoader 传 `generator`。

### 4.2 AdamW 优化器与线性学习率调度器

#### 理论：为什么是 AdamW 而不是 Adam？

Adam = 动量（一阶矩）+ 逐参数自适应步长（二阶矩）。但原始 Adam 把 L2 正则塞进梯度：$g \leftarrow g + \lambda\theta$，随后整个更新被 $1/\sqrt{\hat v}$ 缩放——**权重衰减的强度被自适应学习率扭曲**（梯度历史大的参数衰减反而被压小）。AdamW（Loshchilov & Hutter, 2019）把权重衰减从梯度路径**解耦**，直接作用于参数本身，恢复经典正则语义。微调 Transformer 用 AdamW 是事实标准。

#### 数学：AdamW 完整更新式

第 $t$ 步，梯度 $g_t = \nabla_\theta \mathcal{L}(\theta_{t-1}) \in \mathbb{R}^{|\theta|}$。一、二阶矩估计（均 $\in \mathbb{R}^{|\theta|}$，逐元素运算）：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\, g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)\, g_t \odot g_t
$$

偏差校正（$m_0 = v_0 = 0$ 使早期估计系统性偏小）：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^{t}}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^{t}}
$$

参数更新（注意解耦的衰减项 $\lambda\,\theta_{t-1}$ 不进入自适应分母）：

$$
\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\, \theta_{t-1} \right)
$$

默认超参：$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\epsilon = 10^{-8}$。对比 Adam+L2：其衰减项变成 $\dfrac{\lambda\,\theta_{t-1}}{\sqrt{\hat v_t}+\epsilon}$，被二阶矩归一化扭曲——这就是"解耦"的含义。

学习率调度：线性衰减从 $\eta_0 = 5\times10^{-5}$ 到 0，总步数

$$
T_{\text{total}} = E \cdot \left\lceil \frac{N_{train}}{B} \right\rceil = 3 \times \lceil 3668/8 \rceil = 3 \times 459 = 1377
$$

#### 代码：优化器与调度器

```python
from torch.optim import AdamW

optimizer = AdamW(model.parameters(), lr=5e-5)
# ⚠️ torch.optim.AdamW 默认 weight_decay=0.01
# （而 HF Trainer 默认 weight_decay=0.0 —— 又一个默认值差异）

from transformers import get_scheduler

num_epochs = 3
num_training_steps = num_epochs * len(train_dataloader)  # 3 × 459 = 1377
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,          # 课程默认无 warmup；实践中常设总步数的 6%~10%
    num_training_steps=num_training_steps,
)
print(num_training_steps)  # 1377
# 此后 η_t = 5e-5 × (1 − t/1377)，第 1377 步归零
```

#### 图解：AdamW 单步更新计算图

```mermaid
flowchart TB
    G["g_t = ∇_θ L(θ_{t-1}) ∈ R^{|θ|}"] --> M["m_t = β₁·m_{t-1} + (1−β₁)·g_t"]
    G --> V["v_t = β₂·v_{t-1} + (1−β₂)·g_t ⊙ g_t"]
    M --> MH["偏差校正: m_hat = m_t / (1−β₁^t)"]
    V --> VH["偏差校正: v_hat = v_t / (1−β₂^t)"]
    MH --> U["θ_t = θ_{t-1} − η_t·( m_hat/(√v_hat+ε) + λ·θ_{t-1} )"]
    VH --> U
    TH["解耦权重衰减项 λ·θ_{t-1}<br/>（不经过 √v_hat 归一化）"] --> U
```

#### 工程坑点

> [!WARNING]
> **两套默认值对照表**：
>
> | 参数 | HF Trainer | torch.optim.AdamW |
> | --- | --- | --- |
> | `learning_rate` | `5e-5` | `1e-3` |
> | `weight_decay` | `0.0` | `0.01` |
>
> 复现他人结果前先核对这两项，否则"同样的代码"会给出不同的训练轨迹。

> [!TIP]
> **哪些参数不该衰减**：工业界惯例是对 bias 与 LayerNorm 的仿射参数不做权重衰减（`no_decay` 分组）。Trainer 可通过传入自定义 `optimizers` 实现；手写循环用参数分组（`param_groups`）实现。

### 4.3 The training loop：五步循环

#### 理论：顺序即正确性

训练循环的五个动作必须形成肌肉记忆：**前向 → 算 loss → 反向 → optimizer.step → zero_grad**。清零绝不能省：PyTorch 的 `.grad` 是**累加语义**（这正是梯度累积能成立的机制），不清零等于把上一步梯度叠加进本步。

#### 数学：反向传播与 softmax-CE 梯度

链式法则逐层回传：

$$
\frac{\partial \mathcal{L}}{\partial \theta} = \frac{\partial \mathcal{L}}{\partial z}\cdot\frac{\partial z}{\partial h}\cdot\frac{\partial h}{\partial H}\cdot\frac{\partial H}{\partial \theta}
$$

其中第一环有优雅闭式（softmax + 交叉熵的导数）：

$$
\frac{\partial \mathcal{L}}{\partial z_{i,c}} = \hat{p}_{i,c} - \mathbb{1}\,[\,c = y_i\,] \in \mathbb{R}
$$

即"预测概率减去 one-hot 标签"，随后梯度穿过分类头与 12 层注意力回传到每个参数。

#### 代码：完整训练循环（逐行注释）

```python
import torch
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model.to(device)   # 参数 θ 搬到 GPU

from tqdm.auto import tqdm
progress_bar = tqdm(range(num_training_steps))

model.train()      # 训练模式：启用 dropout
for epoch in range(num_epochs):                      # 3 轮
    for batch in train_dataloader:                   # 每轮 459 个批
        batch = {k: v.to(device) for k, v in batch.items()}  # 数据搬 GPU（同设备才能运算）
        outputs = model(**batch)        # ① 前向：z ∈ R^{8×2}，loss ∈ R
        loss = outputs.loss
        loss.backward()                 # ② 反向：∇_θ L 累加到每个参数的 .grad

        optimizer.step()                # ③ AdamW 更新 θ
        lr_scheduler.step()             # ④ η_t 线性衰减
        optimizer.zero_grad()           # ⑤ 清零，防止梯度跨步累加
        progress_bar.update(1)
```

#### 图解：单步循环状态流

```mermaid
flowchart TB
    EPOCH["epoch in range(3)"] --> BATCH["取 batch → .to(device)"]
    BATCH --> FWD["① forward: outputs = model(**batch)"]
    FWD --> LOSS["loss = outputs.loss ∈ R"]
    LOSS --> BWD["② loss.backward()<br/>.grad 累加 ∇_θ L"]
    BWD --> STEP["③ optimizer.step()<br/>AdamW 更新"]
    STEP --> SCH["④ lr_scheduler.step()"]
    SCH --> ZERO["⑤ optimizer.zero_grad()"]
    ZERO -->|"下一个 batch"| BATCH
```

#### 工程坑点

> [!TIP]
> **单卡显存粗算**（fp32 全参微调，参数量 $\Psi$）：参数 $4\Psi$ + 梯度 $4\Psi$ + AdamW 状态 $(m, v)$ $8\Psi$ = **$16\Psi$ 字节**，再加激活值（$\propto B \cdot L \cdot$ 层数）。BERT-base $\Psi \approx 110\text{M}$ → 静态约 1.8GB + 激活，16GB 卡轻松；但 7B 模型 $16\Psi \approx 112\text{GB}$ → 单卡必须上 LoRA/量化（呼应 Ch10–12 主线）。

> [!NOTE]
> **课程循环少了一样东西：梯度裁剪**。Trainer 默认 `max_grad_norm=1.0`（§3.1），手写循环请自己在 `optimizer.step()` 前加：
> ```python
> torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 防 loss 尖峰
> ```

### 4.4 The evaluation loop：eval 模式 + no_grad + 指标流式累积

#### 理论：训练态与评估态的两个开关

- `model.eval()`：关闭 dropout。训练期 dropout（BERT 取 $p=0.1$）的数学定义：

$$
\mathrm{Dropout}(\mathbf{h})_j = \frac{m_j}{1-p}\, h_j, \qquad m_j \sim \mathrm{Bernoulli}(1-p), \quad \mathbf{h} \in \mathbb{R}^{B \times d}
$$

评估模式下退化为恒等映射——预测才确定、可复现。
- `torch.no_grad()`：不构建自动微分图，显存占用与时间双降。

指标用 `add_batch()` **流式累积**：逐批增量累加混淆计数，最后一次 `compute()`。等价于

$$
\mathrm{Acc} = \frac{\sum_{k} \text{correct}_k}{\sum_{k} |\mathcal{B}_k|}
$$

即分批累加与一次性全局计算严格相等（F1 同理，累积的是 $TP/FP/FN$ 计数而非每批的 F1 值）。

#### 代码：评估循环

```python
import evaluate
metric = evaluate.load("glue", "mrpc")

model.eval()                       # 关闭 dropout
for batch in eval_dataloader:
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():          # 不建反向图：省显存、提速
        outputs = model(**batch)
    logits = outputs.logits                              # ∈ R^{8×2}
    predictions = torch.argmax(logits, dim=-1)           # ŷ ∈ Z^8
    metric.add_batch(predictions=predictions, references=batch["labels"])

metric.compute()
# {'accuracy': 0.8431..., 'f1': 0.8907...}
# 与 §3.2 Trainer 版结果同一量级（差异来自头初始化与洗牌的随机性）
```

#### 图解：评估批处理与指标累积

```mermaid
flowchart LR
    E1["eval batch 1"] --> P1["no_grad 前向 → logits ∈ R^{8×2}"]
    P1 --> A1["argmax → ŷ ∈ Z^8"]
    A1 --> MB["metric.add_batch()<br/>累积 correct / TP / FP / FN"]
    E2["... batch 2–51"] --> MB
    MB --> C["metric.compute()<br/>{'accuracy': 0.843, 'f1': 0.891}"]
```

#### 工程坑点

> [!WARNING]
> **忘 `model.eval()` 会怎样？** dropout 继续随机丢弃 → 验证指标每次不同且系统性偏低。**忘 `torch.no_grad()` 会怎样？** 结果仍然正确，但白白保存整张计算图——显存翻倍、速度变慢。

> [!NOTE]
> `add_batch` 直接接受 GPU 张量（内部自动转 numpy）；`compute()` 后指标对象自动复位，可跨 epoch 复用。

### 4.5 Supercharge your training loop with 🤗 Accelerate

#### 理论：单卡代码到分布式的"三行改动"

前面的循环绑定了单卡假设：手动 `.to(device)`、普通 `loss.backward()`。🤗 Accelerate 把「设备放置 + 分布式包装 + 反向传播」抽象掉：多进程各持一份模型副本、各算自己数据分片的梯度，再通过 **all-reduce 求梯度均值**同步。由于初始参数相同、每步更新相同，所有进程的参数永远一致——等价于在 $P$ 倍大的批上训练。单卡运行时 `Accelerator()` 是透明空操作：**同一份代码，单卡可复现，多卡零改动**。

#### 数学：DDP 梯度同步

$P$ 个进程，进程 $p$ 在本地分片 $\mathcal{B}^{(p)}$ 上计算 $g^{(p)} = \nabla_\theta \mathcal{L}_{\mathcal{B}^{(p)}} \in \mathbb{R}^{|\theta|}$。反向传播期间执行 all-reduce：

$$
\bar{g} = \frac{1}{P}\sum_{p=1}^{P} g^{(p)}
$$

各进程用同一个 $\bar{g}$ 执行相同的 AdamW 更新。有效批大小 $B_{\text{eff}} = B_{\text{device}} \cdot P$；每步通信量 $O(|\theta|)$（梯度分桶并与反向计算流水重叠）。

#### 代码：Accelerate 版训练循环

```python
from accelerate import Accelerator
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, get_scheduler

accelerator = Accelerator()   # 探测环境（单卡/多卡/TPU/混合精度）并初始化

model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
optimizer = AdamW(model.parameters(), lr=3e-5)

# 核心一行：四个对象被包装成（分布式）就绪版本
train_dl, eval_dl, model, optimizer = accelerator.prepare(
    train_dataloader, eval_dataloader, model, optimizer
)
# prepare 之后：模型已就位（无需 .to(device)），DataLoader 已按进程切片

num_epochs = 3
num_training_steps = num_epochs * len(train_dl)  # ⚠️ 用 prepare 之后的 len
lr_scheduler = get_scheduler(
    "linear", optimizer=optimizer,
    num_warmup_steps=0, num_training_steps=num_training_steps,
)

progress_bar = tqdm(range(num_training_steps))

model.train()
for epoch in range(num_epochs):
    for batch in train_dl:
        outputs = model(**batch)       # 无需手动 batch.to(device)
        loss = outputs.loss
        accelerator.backward(loss)     # 替代 loss.backward()：分布式时自动同步梯度

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)
```

启动方式：

```bash
accelerate config          # 交互式回答硬件/混合精度问题，生成配置文件
accelerate launch train.py # 按配置启动分布式训练
```

Notebook（如 Colab TPU）：

```python
from accelerate import notebook_launcher
notebook_launcher(training_function)  # training_function 内包含上述全部代码
```

#### 图解：DDP 梯度 all-reduce

```mermaid
flowchart TB
    subgraph P0 ["进程 0（GPU 0）"]
        D0["数据分片 B^(0)"] --> F0["forward / backward<br/>→ g^(0) ∈ R^{|θ|}"]
    end
    subgraph P1 ["进程 P−1（GPU P−1）"]
        D1["数据分片 B^(P−1)"] --> F1["forward / backward<br/>→ g^(P−1) ∈ R^{|θ|}"]
    end
    F0 --> AR["all-reduce:<br/>ḡ = (1/P)·Σ_p g^(p)"]
    F1 --> AR
    AR --> U["各进程用同一 ḡ 执行 AdamW 更新<br/>→ 参数永远一致，等效 P 倍 batch"]
```

#### 工程坑点

> [!WARNING]
> **三处易错点**：
> ① `num_training_steps` 必须用 **prepare 之后**的 `len(train_dl)`——多卡下 DataLoader 被切片，长度已变短；
> ② 梯度裁剪用 `accelerator.clip_grad_norm_(...)` 而非 torch 原生版（后者只看到本进程的梯度范数）；
> ③ 保存模型前先 `accelerator.wait_for_everyone()`，用 `accelerator.unwrap_model(model)` 脱壳，且只在 `accelerator.is_main_process` 上落盘（否则多进程互相覆盖）。

> [!NOTE]
> **TPU 注意**：依然建议 `padding="max_length"` 固定形状（§2.4 已述），动态形状会触发 TPU 重编译。

### 4.6 Next Steps and Best Practices（通往后续章节）

课程给出的五条生产级建议，其中两条直接呼应你的后续主线：

- **效率**：梯度检查点（以重计算换激活显存，激活内存从 $O(L)$ 层线性降为 $O(\sqrt{L})$）、**参数高效微调（PEFT）**。以 LoRA 为例：冻结 $W_0 \in \mathbb{R}^{d \times d}$，只训练低秩增量

$$
h = W_0 x + \Delta W\, x = W_0 x + B A x, \qquad A \in \mathbb{R}^{r \times d},\ B \in \mathbb{R}^{d \times r},\ r \ll d
$$

可训练参数从 $d^2$ 降到 $2rd$（$r=8, d=768$ 时约 1/64）——这是 Ch10–12（QLoRA / DPO / GRPO）主线的起点。
- **评估**：多指标综合评估（别只看 acc）；**超参搜索**（Optuna / Ray Tune）；**训练监控**（学习曲线 + 实验跟踪，见 §5）；**模型分享**（Chapter 4）。

> [!TIP]
> **什么时候弃用 Trainer 手写循环？** 需要非标准损失（对比学习、蒸馏）、自定义采样策略、逐层梯度操作、研究性魔改时。标准分类/序列标注/因果语言建模 → Trainer（或 trl 的 SFTTrainer）永远是第一选择：**先有 baseline，再谈魔改**。

### 4.7 Section Quiz（参考作答）

1. **Adam 与 AdamW 的核心区别？** AdamW 把权重衰减从梯度路径解耦、直接作用于参数，避免被自适应因子 $1/\sqrt{\hat v}$ 扭曲。
2. **训练循环的正确顺序？** forward → loss → backward →（梯度裁剪）→ `optimizer.step()` → `lr_scheduler.step()` → `zero_grad()`。
3. **Accelerate 主要帮什么？** 抽象设备放置/分布式/混合精度差异，同一份代码跑单卡、多卡、TPU。
4. **为什么要把 batch 搬到 device？** PyTorch 要求参与运算的张量同设备；搬到 GPU 才能用并行算力。
5. **评估前 `model.eval()` 做什么？** 关闭 dropout（BERT 无 BatchNorm），使评估确定化。
6. **`torch.no_grad()` 的目的？** 不构建自动微分图 → 省显存、提速。
7. **用 Accelerate 后哪三处改动？** `prepare()` 包装四对象；删手动 `.to(device)`；`loss.backward()` → `accelerator.backward(loss)`。

---

## §5 Understanding Learning Curves（读懂学习曲线）

训完不等于训好。本节学习把训练过程"可视化诊断"：曲线长什么样 → 说明什么 → 怎么修。

### 5.1 What are Learning Curves：定义与记录方式

#### 理论

学习曲线 = 训练过程中指标随步数/轮数的轨迹。两条核心曲线：

- **loss 曲线** $\mathcal{L}_{train}(t)$（及验证集 $\mathcal{L}_{val}(t)$）：模型误差，连续量。健康形态：初期高 → 单调下降 → 收敛到低位平台。
- **accuracy 曲线**：正确率，离散量，总体上升，常呈台阶状。

Trainer 逐批计算指标并按 `logging_steps` 写日志，可接 [Weights & Biases](https://wandb.ai/) 或 TensorBoard 可视化。**收敛（convergence）**：loss 趋平、验证指标稳定，说明模型已学到数据中的模式，可以投入使用。

#### 数学：为什么 accuracy 曲线是"台阶状"而 loss 是光滑的

loss 是 logits 的连续（甚至光滑）函数；accuracy 则是**分段常数**函数：

$$
\mathrm{acc}(\mathbf{Z}) = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\big[\arg\nolimits_{c} z_{i,c} = y_i\big], \qquad \mathbf{Z} \in \mathbb{R}^{N \times C}
$$

logits 连续微变时，只有当某样本跨越决策边界（二分类即 $\hat{p}_i = 0.5$ 处）时 acc 才跳变一格；而同样的变化会连续地反映在 loss 上。例：二分类中预测 0.3 → 0.4（真值 1），预测仍是错（都舍入为 0），**acc 不变**；但 0.4 比 0.3 更接近 1，**loss 下降**——这就是"loss 在降、acc 走平台"的微观机制。

#### 代码：让 Trainer 记录曲线（W&B / TensorBoard）

```python
from transformers import Trainer, TrainingArguments
import wandb
wandb.init(project="transformer-fine-tuning", name="bert-mrpc-analysis")
# 无 W&B 账号的替代方案：TrainingArguments(..., report_to="tensorboard")，
# 之后用 tensorboard --logdir ./results 查看

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="steps", eval_steps=50,   # 每 50 步评估 → 得到验证曲线
    save_steps=100,
    logging_steps=10,                       # 每 10 步记录训练指标
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    report_to="wandb",
)
trainer = Trainer(
    model=model, args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)
trainer.train()   # train/eval loss、accuracy 曲线自动进仪表盘
```

### 5.2 Interpreting Learning Curve Patterns：四态诊断

#### 图解：诊断决策树

```mermaid
flowchart TB
    Q1{"训练 loss 持续下降吗？"}
    Q1 -->|"否：训练/验证 loss 双高、早早平台"| UF["欠拟合 underfitting<br/>加大模型 / 多训几轮 / 调高 lr / 查数据"]
    Q1 -->|"是"| Q2{"验证 loss 上升或停滞？"}
    Q2 -->|"是：泛化间隙持续拉大"| OF["过拟合 overfitting<br/>早停 / 正则 / 更多数据"]
    Q2 -->|"否"| Q3{"曲线剧烈震荡？"}
    Q3 -->|"是"| ER["不稳定 erratic<br/>降 lr / 增大 batch / 梯度裁剪"]
    Q3 -->|"否"| OK["健康收敛 ✓"]
```

#### (a) 健康曲线（Healthy）

训练与验证 loss 平滑下降、彼此贴近、共同收敛。量化特征：**泛化间隙**

$$
\Delta(t) = \mathcal{L}_{val}(t) - \mathcal{L}_{train}(t)
$$

始终小且稳定（$\Delta > 0$ 正常，只要不持续扩大）。

#### (b) 过拟合（Overfitting）

症状：训练 loss 继续降而验证 loss 上翘/停滞，训练 acc ≫ 验证 acc。数学特征：

$$
\mathcal{L}_{train}(t) \downarrow \ \text{但} \ \mathcal{L}_{val}(t) \uparrow \ \text{或停滞}, \qquad \Delta(t)\ \text{持续增大}
$$

对策：正则化（dropout、weight decay）、**早停（early stopping）**、数据增强、降低模型复杂度。

**早停的形式化**：在所有评估时刻中取验证最优

$$
t^{*} = \arg\min_{t \in \mathcal{T}_{eval}}\ \mathcal{L}_{val}(t)
$$

实现上用 patience 计数器：连续 $p$ 次评估无改进则停止，训练结束后回载 $t^{*}$ 时刻的权重。

```python
from transformers import EarlyStoppingCallback

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="steps", eval_steps=100,
    save_strategy="steps", save_steps=100,    # 必须与 eval 对齐，否则无法回载
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss", greater_is_better=False,
    num_train_epochs=10,                      # 上限设高，由早停决定实际轮数
)
trainer = Trainer(
    model=model, args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],  # 3 次无改进即停
)
```

```mermaid
stateDiagram-v2
    [*] --> Training
    Training --> Eval : 每 eval_steps 触发
    Eval --> Reset : val 指标创新高
    Eval --> Count : 无改进
    Reset --> Training : patience 计数清零
    Count --> Training : 计数 < patience
    Count --> Stop : 计数 ≥ patience
    Stop --> LoadBest : load_best_model_at_end 回载 t* 权重
    LoadBest --> [*]
```

#### (c) 欠拟合（Underfitting）

症状：训练/验证 loss 双双停在高位、早早平台。原因：模型容量不足、学习率太低学不动、数据太少或不代表真实分布、正则过强。对策：换更大模型、增加轮数、调整学习率、检查数据质量。课程示例（加轮数）：

```python
training_args = TrainingArguments(output_dir="./results", num_train_epochs=10)  # 3 → 10
```

#### (d) 不稳定曲线（Erratic）

症状：loss/acc 高频震荡、无清晰趋势。数学根源——mini-batch 梯度估计的方差：

$$
\mathrm{Var}\big[\hat{g}\big] \approx \frac{1}{B}\,\mathrm{Var}_{i}\big[\nabla_\theta \ell_i\big]
$$

噪声量级 $\propto 1/B$：batch 太小 → 梯度方向抖。学习率过大则直接越过极小点（经验稳定性与损失曲面曲率相关：$\eta \lesssim 2/\lambda_{\max}(\nabla^2 \mathcal{L})$）。对策：**降低学习率**、增大 batch、梯度裁剪、检查预处理。课程示例：

```python
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=1e-5,              # 调低学习率
    per_device_train_batch_size=32,  # 增大 batch，梯度方差减半
)
```

> [!NOTE]
> **勘误**：官方课程此处的 diff 示例写作 `-learning_rate=1e-5, +learning_rate=1e-4`（即调高），与其正文 "lower the learning rate" 矛盾，应为笔误。本笔记按正文语义修正为**调低**。

#### 检查清单：训练中 / 训练后

| 时机 | 检查项 |
| --- | --- |
| 训练中 | ① loss 还在降还是已平台？② 验证 loss 是否开始上翘（过拟合）？③ 曲线太抖（lr 过高）还是太平（lr 过低）？④ 有无突刺（数据毒点/数值溢出）？ |
| 训练后 | ① 最终指标达标？② 更少轮数能否达到同等性能（效率）？③ 训练/验证差距多大（泛化）？④ 继续训还有收益吗（趋势）？ |

#### 工程坑点

> [!WARNING]
> **早停三件套必须对齐**：`eval_strategy` 与 `save_strategy` 的步频要匹配（通常相等），否则 `load_best_model_at_end=True` 会因找不到对应 checkpoint 而报错；`metric_for_best_model` 要与 `greater_is_better` 语义一致（loss → `False`；accuracy/F1 → `True`）。

> [!TIP]
> **patience 怎么设**：评估太频繁时验证曲线自身抖动大，`patience=1` 容易误停。经验法则：让 `patience × eval_steps` 覆盖约 0.5–1 个 epoch。

### 5.3 Section Quiz（参考作答）

1. **训练 loss 降、验证 loss 升说明什么？** 过拟合。
2. **为什么 accuracy 曲线呈台阶状？** accuracy 是 logits 的分段常数函数，只有跨过决策边界才跳变；loss 连续。
3. **曲线剧烈震荡怎么办？** 降学习率、增大 batch、加梯度裁剪、检查数据。
4. **何时考虑早停？** 验证指标连续 patience 次评估不再提升时。
5. **欠拟合的信号？** 训练/验证 loss 双高、早平台 → 加容量、多训、调高学习率、查数据。

---

## §6 Fine-tuning, Check!（章节总结）

本章能力清单：

| # | 能力 | 关键 API / 概念 |
| --- | --- | --- |
| 1 | 从 Hub 加载并检查数据集 | `load_dataset("glue", "mrpc")`、`features` / `ClassLabel` |
| 2 | 句对预处理与动态填充 | `tokenizer(A, B)`、`map(batched=True)`、`DataCollatorWithPadding` |
| 3 | 高层微调 | `Trainer` + `TrainingArguments` + `processing_class` + `compute_metrics` |
| 4 | 手写完整训练循环 | `DataLoader` + `AdamW` + `get_scheduler("linear")` + 五步循环 |
| 5 | 无缝分布式 | `Accelerator.prepare()` + `accelerate launch` |
| 6 | 训练诊断 | 学习曲线四态 + 早停 |
| 7 | 现代优化技巧 | 混合精度（fp16/bf16）、梯度累积、梯度裁剪 |

> [!NOTE]
> **下一章预告**：把训好的模型与 tokenizer 分享回 Hub——`push_to_hub`、模型卡（model card）、版本管理。微调产出只有**可复现、可分享**才算完整。

---

## §7 End-of-chapter Certificate（章末认证）

官方流程：登录 Hugging Face 账号 → 完成章末选择题测验（覆盖监督微调基础）→ 获得证书。本笔记各节的 "Section Quiz（参考作答）" 即为备考材料。建议自测达标线：全部 23 题中 ≥19 题能秒答。

---

## 附录

### A. 单卡显存速查表（全参微调，参数量 $\Psi$）

| 场景 | 每参数字节数 | BERT-base（$\Psi \approx 110\text{M}$） | 7B 模型 |
| --- | --- | --- | --- |
| fp32 推理 | 4 | ~0.44 GB | ~28 GB |
| fp16/bf16 推理 | 2 | ~0.22 GB | ~14 GB |
| fp32 全参微调 | 16（参数 4 + 梯度 4 + AdamW 8） | ~1.8 GB + 激活 | ~112 GB（单卡不可行） |
| 混合精度微调 | ≈18（含 fp32 主权重） | ~2.0 GB + 激活 | ~126 GB → 必须 PEFT/量化 |

激活值近似 $\propto B \cdot L \cdot d \cdot (\text{层数})$；降显存三板斧：减 batch、动态填充压 $L$、梯度检查点。

### B. 端到端可复现脚本（单卡直接跑）

```python
"""finetune_bert_mrpc.py — BERT-base × MRPC 完整微调（单卡 ≤16GB 可复现）
运行：python finetune_bert_mrpc.py  或  accelerate launch finetune_bert_mrpc.py
"""
import torch
import evaluate
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_scheduler)
from accelerate import Accelerator

CHECKPOINT = "bert-base-uncased"
NUM_EPOCHS, BATCH_SIZE, LR = 3, 8, 5e-5

# 1) 数据（§2）
raw_datasets = load_dataset("glue", "mrpc")
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
tokenized_datasets = raw_datasets.map(
    lambda ex: tokenizer(ex["sentence1"], ex["sentence2"], truncation=True),
    batched=True)
tokenized_datasets = (tokenized_datasets
                      .remove_columns(["sentence1", "sentence2", "idx"])
                      .rename_column("label", "labels"))
tokenized_datasets.set_format("torch")
collator = DataCollatorWithPadding(tokenizer=tokenizer)

train_dl = DataLoader(tokenized_datasets["train"], shuffle=True,
                      batch_size=BATCH_SIZE, collate_fn=collator)
eval_dl = DataLoader(tokenized_datasets["validation"],
                     batch_size=BATCH_SIZE, collate_fn=collator)

# 2) 模型 / 优化器 / 调度器（§4.2）
model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=2)
optimizer = AdamW(model.parameters(), lr=LR)
num_training_steps = NUM_EPOCHS * len(train_dl)
lr_scheduler = get_scheduler("linear", optimizer=optimizer,
                             num_warmup_steps=0,
                             num_training_steps=num_training_steps)

# 3) Accelerate：单卡透明、多卡零改动（§4.5）
accelerator = Accelerator()
train_dl, eval_dl, model, optimizer = accelerator.prepare(
    train_dl, eval_dl, model, optimizer)

# 4) 训练 + 每轮验证（§4.3–4.4）
metric = evaluate.load("glue", "mrpc")
progress = tqdm(range(num_training_steps))
for epoch in range(NUM_EPOCHS):
    model.train()
    for batch in train_dl:
        accelerator.backward(model(**batch).loss)
        accelerator.clip_grad_norm_(model.parameters(), 1.0)  # 与 Trainer 默认一致
        optimizer.step(); lr_scheduler.step(); optimizer.zero_grad()
        progress.update(1)

    model.eval()
    for batch in eval_dl:
        with torch.no_grad():
            logits = model(**batch).logits
        metric.add_batch(predictions=torch.argmax(logits, dim=-1),
                           references=batch["labels"])
    print(f"epoch {epoch}: {metric.compute()}")
    # 期望 ≈ {'accuracy': 0.84–0.86, 'f1': 0.89–0.90}

# 5) 保存（仅主进程）
accelerator.wait_for_everyone()
if accelerator.is_main_process:
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.save_pretrained("./bert-mrpc-finetuned")
    tokenizer.save_pretrained("./bert-mrpc-finetuned")
```

### C. 参考文献

1. Dolan, W. B., & Brockett, C. (2005). *Automatically Constructing a Corpus of Paraphrases.* IWP 2005.
2. Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL. arXiv:1810.04805.
3. Wang, A., et al. (2018). *GLUE: A Multi-Task Benchmark for Natural Language Understanding.* arXiv:1804.07461.
4. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR. arXiv:1711.05101.
5. HF LLM Course Chapter 3: https://huggingface.co/learn/llm-course/chapter3/1
6. 官方文档：[Trainer](https://huggingface.co/docs/transformers/main_classes/trainer) · [Datasets](https://huggingface.co/docs/datasets/) · [Evaluate](https://huggingface.co/docs/evaluate/) · [Accelerate](https://huggingface.co/docs/accelerate/)

---

*笔记编号：Chapter 3 = 官方 HF LLM Course Chapter 3 · Fine-tuning a pretrained model（2026-08-22 起编号已与官方课程对齐）*
*模板：理论 ➔ 数学（含维度说明）➔ 逐行对应代码 ➔ Mermaid 图解 ➔ 工程坑点（Micro-Loop Architecture）*
