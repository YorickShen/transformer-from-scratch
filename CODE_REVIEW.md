# transformer-from-scratch 代码审查报告

> 审查范围：`config.py` / `dataset.py` / `model.py` / `train.py` / `.gitignore`
> 严重级别：🔴 致命（运行必崩）｜🟠 逻辑错误（能跑但结果错）｜🟡 命名/规范问题

---

## 一、`config.py`

### 🔴 1.1 `model_basename` 键名不存在（`get_weight_file_path`）
**位置**：第 22 行
```python
model_basename = config['model_basename']
```
`get_config()` 里定义的键是 `"model_filename"`（第 13 行），根本没有 `"model_basename"`。一旦调用 `get_weight_file_path` 就会抛 `KeyError`。

### 🔴 1.2 `Path('.' / model_folder / model_filename)` 类型错误
**位置**：第 24 行
```python
return str(Path('.' / model_folder / model_filename))
```
`'.'` 是字符串，字符串不支持 `/` 运算符，会抛 `TypeError: unsupported operand type(s) for /: 'str' and 'str'`。应写成 `Path('.') / model_folder / model_filename`。

### 🟡 1.3 `tokenizer_file` 没有目录前缀
**位置**：第 15 行
`"tokenizer_file":"tokenizer_{0}.json"` 会把 tokenizer 直接写到项目根目录，而不是单独的 `tokenizers/` 目录（代码里第 96 行注释暗示原本想放 `../tokenizers/`）。建议统一加前缀。

---

## 二、`dataset.py`

### 🔴 2.1 `self.seq_len` 从未赋值
**位置**：`__init__` 第 9–17 行
构造函数接收了 `seq_len` 参数，但**从未执行 `self.seq_len = seq_len`**。后面第 33、34、64、65、66 行都引用了 `self.seq_len`，运行时一定 `AttributeError`。

### 🔴 2.2 `tokrn_to_id` 拼写错误
**位置**：第 18、19、20 行
```python
self.sos_token = torch.Tensor([tokenizer_src.tokrn_to_id(['[SOS]'])], dtype=torch.int64)
```
- `tokrn_to_id` → 应为 `token_to_id`，否则 `AttributeError`。
- `token_to_id` 接收**字符串**而非列表，应传 `'[SOS]'` 而不是 `['[SOS]']`。
- `torch.Tensor(...)` 不接受 `dtype` 参数，应使用 `torch.tensor(...)`。

三处错误叠加在一行里。

### 🔴 2.3 目标端用了错误的 tokenizer 和错误的方法
**位置**：第 31 行
```python
dec_input_tokens = self.tokenizer_src.decode(tgt_text).ids
```
- 应使用 `self.tokenizer_tgt`（目标语言分词器），而不是 `tokenizer_src`。
- `decode` 接收的是 token id 列表、返回字符串，根本没有 `.ids` 属性；应使用 `encode`。

正确写法应为 `self.tokenizer_tgt.encode(tgt_text).ids`。

### 🟠 2.4 pad_token 是张量却被当成标量重复
**位置**：第 44、52、60 行
```python
torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64)
```
`self.pad_token` 是一个 1 维张量，`[tensor] * n` 得到的是「张量列表」，`torch.tensor(...)` 在新版 PyTorch 里会警告甚至报错。更稳妥的写法是 `torch.full((n,), self.pad_token.item(), dtype=torch.int64)`，或直接把 `sos/eos/pad_token` 定义为 Python int。

### 🟡 2.5 类名拼写：`BillingualDataset`
**位置**：第 7 行
正确拼写是 `Bilingual`（一个 l），不是 `Billingual`（两个 l）。仅影响可读性，不影响运行。

### 🟡 2.6 `causal_mask` 中的多余逗号
**位置**：第 80 行
```python
torch.ones(1, size, size,)
```
尾部多了一个逗号，虽然 Python 允许，但属于笔误。

---

## 三、`model.py`

### 🔴 3.1 `nn.embedding` 应为 `nn.Embedding`
**位置**：第 12 行
```python
self.embedding = nn.embedding(vocab_size,d_model)
```
PyTorch 类名首字母大写，否则 `AttributeError: module 'torch.nn' has no attribute 'embedding'`。

### 🔴 3.2 `LayerNomalization.__int__` 拼写错误（致命）
**位置**：第 51 行
```python
def __int__(self,eps:float = 10**-6) -> None:
```
`__int__` 是「转换为整数」的魔术方法，不是构造函数！这意味着 `__init__` 实际上**从未被调用**，`self.eps`、`self.alpha`、`self.bias` 全都不会被创建。任何用到 LayerNorm 的地方都会 `AttributeError`。应为 `__init__`。

### 🔴 3.3 `Transformer.decode` 调用了 `self.encoder` 而非 `self.decoder`
**位置**：第 221 行
```python
def decode(self,encoder_output,src_mask,tgt,tgt_mask):
    tgt = self.tgt_embed(tgt)
    tgt = self.tgt_pos(tgt)
    return self.encoder(tgt, encoder_output, src_mask, tgt_mask)  # ← 应为 self.decoder
```
这是非常严重的逻辑错误：解码阶段本应走 decoder，结果走了 encoder。encoder 的 forward 签名是 `(x, mask)`，传入 4 个参数会直接 `TypeError`。

### 🔴 3.4 `ProjectionLayer` / `Transformer.project` 参数名与引用不符
**位置**：第 223–224 行
```python
def project(self,s):
    return self.projection_layer(x)   # ← x 未定义
```
参数是 `s`，函数体却引用 `x`，运行即 `NameError`。

### 🔴 3.5 `query.shape(0)` 把属性当方法调用 + `tranpose` 拼写错误
**位置**：第 112 行
```python
query = query.view(query.shape(0),query.shape(1),self.h,self.d_k).tranpose(1,2)
```
- `shape` 是 `torch.Size` 对象，不可调用，应为 `query.shape[0]` 或 `query.size(0)`。
- `tranpose` → 应为 `transpose`，少了一个 `s`。
- 第 113、114 行的 `key`、`value` 同样问题（不过它们用了 `.shape[0]`，只有 `query` 这行错了 `.shape(0)`，但三行的 `transpose` 都拼对了？再核对：第 112 行 `tranpose`，第 113 行 `transpose`，第 114 行 `transpose`。所以只有第 112 行两个错误叠加）。

### 🔴 3.6 `ResidualConnection.__init__` 中 `super.__init__()` 写法错误
**位置**：第 126 行
```python
super.__init__()
```
`super` 是内置函数，应写成 `super().__init__()`（加括号才能拿到代理对象）。当前写法会 `AttributeError: type object 'super' has no attribute '__init__'`。

### 🔴 3.7 `DecoderBlock` 中 `nn.Module([...])` 应为 `nn.ModuleList`
**位置**：第 168 行
```python
self.residual_connections = nn.Module([ResidualConnection(dropout) for _ in range(3)])
```
`nn.Module` 不能这样调用，应使用 `nn.ModuleList([...])`。否则 `TypeError: Module.__init__() takes 1 positional argument`。

### 🔴 3.8 `bulid_transformer` 中 `nn.Module(encoder_blocks)` 应为 `nn.ModuleList`
**位置**：第 255、256 行
```python
encoder = Encoder(nn.Module(encoder_blocks))
decoder = Decoder(nn.Module(decoder_blocks))
```
同样错误，应为 `nn.ModuleList(encoder_blocks)` / `nn.ModuleList(decoder_blocks)`。`Encoder`/`Decoder` 的类型注解也是 `nn.ModuleList`（第 150、179 行），与这里传参对不上。

### 🟠 3.9 `LayerNomalization.bias` 初始化为 ones 不合理
**位置**：第 55 行
```python
self.bias = nn.Parameter(torch.ones(1))#用于相加
```
LayerNorm 的 bias（shift）通常初始化为 **0**，而非 1。`alpha` 用 ones 是对的，bias 用 ones 不符合常见实现，会让初始输出整体偏移。

### 🟡 3.10 类名拼写问题
- 第 19 行 `PositionEncoding` → 惯用名是 `PositionalEncoding`。
- 第 49 行 `LayerNomalization` → 应为 `LayerNormalization`（`Nomalization` 拼错了）。
- 第 228 行函数名 `bulid_transformer` → 应为 `build_transformer`（`bulid` 拼错了）。

注意：`train.py` 里 `from model import bulid_transformer` 是按当前拼写导入的，所以**改名时两边要同步改**，否则会 `ImportError`。

### 🟡 3.11 `attention` 方法签名 `mask,dropout` 缺少类型注解和空格
**位置**：第 93 行
```python
def attention(query, key, value,mask,dropout:nn.Dropout):
```
`mask` 后无类型注解；参数间逗号后无空格。仅风格问题。

---

## 四、`train.py`

### 🔴 4.1 `config['period']` 键名不存在
**位置**：第 161 行
```python
if config['period']:
```
`get_config()` 里定义的是 `"preload"`（第 14 行），没有 `"period"`。预加载逻辑永远进不去，且一旦配置改了会 `KeyError`。应为 `config['preload']`。

### 🔴 4.2 `random_split` 调用签名完全错误
**位置**：第 118 行
```python
train_ds_raw, val_ds_raw = random_split(train_ds_size,val_ds_size)
```
`torch.utils.data.random_split` 的签名是 `random_split(dataset, lengths, ...)`：
- 第一个参数应是**数据集** `ds_raw`，而不是整数 `train_ds_size`。
- 第二个参数应是**长度列表** `[train_ds_size, val_ds_size]`，而不是两个整数。

当前写法会 `TypeError`。

### 🔴 4.3 `proj_output = model.project(decoder_mask)` 传错了参数
**位置**：第 184 行
```python
proj_output = model.project(decoder_mask)
```
应传入 decoder 的输出 `decoder_output`，而不是 `decoder_mask`。投影层接的是隐状态张量，传 mask 会让 `nn.Linear` 在形状完全不对的张量上运算，直接报错或产出垃圾结果。这是训练循环的核心 bug。

### 🔴 4.4 `get_all_sentence` 中 `item['translation'](lang)` 把字典当函数调用
**位置**：第 92 行
```python
yield item['translation'](lang)
```
`item['translation']` 是一个 dict（如 `{'en': '...', 'it': '...'}`），不可调用。应为 `item['translation'][lang]`。`TypeError: 'dict' object is not callable`。

### 🔴 4.5 `model_out.batch().cpu().numpy()` 中 `batch()` 不是张量方法
**位置**：第 73 行
```python
model_out_text = tokenizer_tgt.decode(model_out.batch().cpu().numpy())
```
`torch.Tensor` 没有 `batch()` 方法。应使用 `.detach()` 或直接 `.cpu().tolist()`。推测原意是 `model_out.detach().cpu().numpy()`。

### 🟠 4.6 统计 `max_len_tgt` 时用了错误的 tokenizer
**位置**：第 128 行
```python
tgt_ids = tokenizer_src.encode(item['translation'][config['lang_tgt']]).ids
```
目标语言长度统计用了 `tokenizer_src`，应为 `tokenizer_tgt`。结果是 `max_len_tgt` 实际反映的是源分词器对目标文本的编码长度，统计意义错误（虽然不会崩，但打印信息有误导，后续若用这个值做截断也会出问题）。

### 🟠 4.7 `run_validation` 的 `global_state` 形参与 `global_step` 实参不匹配
**位置**：第 50 行定义 `global_state`，第 204 行实参传 `global_step`
```python
def run_validation(..., global_state, writer, num_examples=2):   # 形参
run_validation(..., global_step, writer)                         # 实参
```
名称不一致但不会报错（Python 按位置传参）。不过函数内部从未使用 `global_state`，该参数目前是死代码，推测是占位待补 TensorBoard 记录逻辑。

### 🟡 4.8 `batch_iterater` 拼写
**位置**：第 173、174、189、204 行
`iterater` → 应为 `iterater` 的正确拼写 `iterator`（或 `batch_iterator`）。仅命名问题。

### 🟡 4.9 `run_validation` 默认 `num_examples=2`，但函数名暗示会跑完整个验证集
**位置**：第 50、85 行
只跑 2 条就 `break`，对验证来说样本太少，无法反映真实 BLEU/损失。建议改为可配置或跑完整验证集。

### 🟡 4.10 `torch.load` 缺少 `weights_only` 参数
**位置**：第 164 行
```python
state = torch.load(model_filename)
```
PyTorch ≥ 2.6 默认 `weights_only=True` 会拒绝加载含任意对象的 checkpoint；若 checkpoint 里有非张量字段（这里只有 int 和 dict），建议显式 `weights_only=False` 以避免警告或加载失败。

---

## 五、`.gitignore`

### 🟠 5.1 未忽略训练产物目录
`get_config()` 里定义了 `weights/`（`model_folder`）、`runs/`（`experiment_name`）、`tokenizer_*.json`（`tokenizer_file`），这些都是训练/构建时生成的产物，但 `.gitignore` 里**都没有**忽略。建议补充：
```
weights/
runs/
tokenizer_*.json
```

### 🟡 5.2 `__pycache__/` 已被忽略但仍存在于工作区
仓库里已存在 `__pycache__/config.cpython-310.pyc` 等文件，说明是在加入 `.gitignore` 之前就提交了。建议用 `git rm -r --cached __pycache__` 从索引中移除（文件本身保留）。

---

## 六、问题汇总（按严重级别）

### 🔴 致命错误（运行必崩，共 13 处）
| # | 文件 | 行 | 问题 |
|---|------|----|------|
| 1 | config.py | 22 | `config['model_basename']` 键不存在 |
| 2 | config.py | 24 | `Path('.' / ...)` 字符串不能用 `/` |
| 3 | dataset.py | 9–17 | `self.seq_len` 从未赋值 |
| 4 | dataset.py | 18–20 | `tokrn_to_id` 拼写错 + 列表传参 + `torch.Tensor` 不支持 dtype |
| 5 | dataset.py | 31 | 目标端用 `tokenizer_src.decode(...).ids`，方法与分词器都错 |
| 6 | model.py | 12 | `nn.embedding` 应为 `nn.Embedding` |
| 7 | model.py | 51 | `__int__` 应为 `__init__`，LayerNorm 完全未初始化 |
| 8 | model.py | 221 | `decode` 里调用了 `self.encoder` 而非 `self.decoder` |
| 9 | model.py | 224 | `project` 参数 `s` 却引用未定义的 `x` |
| 10 | model.py | 112 | `query.shape(0)` 属性当方法 + `tranpose` 拼写错 |
| 11 | model.py | 126 | `super.__init__()` 应为 `super().__init__()` |
| 12 | model.py | 168 | `nn.Module([...])` 应为 `nn.ModuleList([...])` |
| 13 | model.py | 255–256 | `nn.Module(...)` 应为 `nn.ModuleList(...)` |
| 14 | train.py | 92 | `item['translation'](lang)` 把 dict 当函数调用 |
| 15 | train.py | 118 | `random_split` 签名完全错误 |
| 16 | train.py | 161 | `config['period']` 应为 `config['preload']` |
| 17 | train.py | 184 | `model.project(decoder_mask)` 应传 `decoder_output` |
| 18 | train.py | 73 | `model_out.batch()` 不存在的方法 |

### 🟠 逻辑错误（能跑但结果错，共 4 处）
- model.py:55 — LayerNorm 的 bias 初始化为 ones
- train.py:128 — 统计目标长度用了源分词器
- train.py:50/204 — `global_state` 形参与实参不一致（死代码）
- .gitignore — 未忽略 `weights/` `runs/` `tokenizer_*.json`

### 🟡 命名/规范问题（共 7 处）
- dataset.py:7 — `BillingualDataset` 拼写
- model.py:19 — `PositionEncoding` 拼写
- model.py:49 — `LayerNomalization` 拼写
- model.py:228 — `bulid_transformer` 拼写（注意 train.py 同步导入）
- train.py:173 — `batch_iterater` 拼写
- dataset.py:80 — `torch.ones(1, size, size,)` 多余逗号
- train.py:164 — `torch.load` 缺 `weights_only` 参数

---

## 七、修复建议优先级

1. **先修红色致命错误**——当前代码 `python train.py` 一定在 `dataset.py` 的 `self.seq_len` 或 `tokrn_to_id` 处就崩，根本跑不到训练。
2. **再修橙色逻辑错误**——尤其是 `model.project(decoder_mask)` 和 `Transformer.decode` 调 `encoder`，这两处即使绕过崩溃也会让训练完全无效。
3. **最后清理黄色命名问题**——建议一次性改完 `build_transformer` / `BilingualDataset` / `LayerNormalization` / `PositionalEncoding` 等拼写，并同步 `train.py` 的 import。
4. **补充 `.gitignore`**——在开始训练前就把 `weights/`、`runs/`、`tokenizer_*.json` 加入忽略，避免误提交大文件（呼应你 minimind 仓库踩过的坑）。

> 提醒：按你之前的偏好「别动代码」，以上仅列出问题与修改方向，**未对任何文件做改动**。需要我按优先级逐个修复时再告诉我。

---

## 八、环境复现排障记录（2026-08-22）

> 以下不是代码 bug，而是 `requirements.txt` 缺少版本约束导致的**传递依赖冲突**。
> 背景：项目固定了 `datasets==2.15.0`（2023 年底），但没有固定它的下游依赖，pip 会拉到 2025/2026 年的新版，产生一系列不兼容。

### 问题链（按出现顺序）

1. **`ImportError: cannot import name 'HfFolder' from 'huggingface_hub'`**
   - 根因：`datasets==2.15.0` 内部 `from huggingface_hub import HfFolder`，但新版 `huggingface_hub`（≥0.27）已移除 `HfFolder`。
   - 修复：`huggingface_hub==0.19.3`（与 datasets 2.15.0 同代）。

2. **`ssl.SSLError: [ASN1: NOT_ENOUGH_DATA] not enough data`**
   - 根因：新版 `aiohttp`（≥3.10）在模块导入阶段就创建 SSL 上下文、读取 Windows 证书库，而你的 Windows 证书库解析失败。旧版（3.9.x）是延迟创建的。
   - 修复：`aiohttp==3.9.5`，并加 `certifi==2024.2.2` 兜底（用 certifi 的 CA 包代替 Windows 证书库）。

3. **`NumPy 1.x compiled module cannot run in NumPy 2.0.2`**
   - 根因：`torch==2.0.1` 用 NumPy 1.x 编译，但 pip 装到了 `numpy 2.0.2`。
   - 修复：`numpy<2`。

4. **`requests.exceptions.SSLError: SSLZeroReturnError: TLS/SSL connection has been closed (EOF)`**
   - 根因：**不是证书问题**（certifi 已修好 ASN1），而是 GFW 对 `huggingface.co` / `hf-mirror.com` 的 SNI 重置。
   - 修复：设置 `HTTPS_PROXY` 让 Python 走本地代理（Python 默认不读系统代理）。
   - 运行时命令：`$env:HTTPS_PROXY="http://127.0.0.1:7890"`（端口按你的代理软件改）。

### 最终 requirements.txt 新增的约束

```txt
huggingface_hub==0.19.3   # datasets 2.15.0 的同代依赖，新版移除了 HfFolder
aiohttp==3.9.5            # ≥3.10 在导入时创建 SSL 上下文，Windows 证书库会崩
aiosignal==1.3.1         # aiohttp 的传递依赖，固定版本避免漂移
frozenlist==1.4.1
multidict==6.0.4
yarl==1.9.3
async-timeout==4.0.3
certifi==2024.2.2        # 用 certifi 的 CA 包绕过 Windows 证书库
numpy<2                  # torch 2.0.1 用 NumPy 1.x 编译，不兼容 NumPy 2
```

### 经验总结：为什么 requirements.txt 要「过度固定」

这个项目的核心包（torch/datasets/tokenizers）都固定了版本，但它们的**传递依赖**没有固定。pip 默认装最新版，于是：

- `datasets` 不变，但它内部的 `huggingface_hub` 调用接口变了 → ImportError
- `aiohttp` 升级后行为变了（导入时建 SSL 上下文）→ SSLError
- `numpy` 大版本升级了 ABI → 运行时崩溃

教训：对于**指定了旧版核心包**的项目，传递依赖也要一起固定，否则复现时一定会踩到「核心包没变但环境变了」的坑。固定传递依赖有两种方式：

1. **手动加约束**（本次做法）：把出问题的传递依赖显式写进 requirements.txt。
2. **用 `pip freeze > requirements.lock`** 生成完整快照——适合「环境修好后锁死一切」的场景，但可读性差。

本项目选了方式 1，只固定出问题的几个包，保持 requirements.txt 可读。

### 运行环境启动清单（国内复现必看）

每次在新终端跑 `train.py` 前都要设这些环境变量：

```powershell
# 1. 让 Python 走本地代理（端口按你的代理软件改，Clash 默认 7890）
$env:HTTPS_PROXY="http://127.0.0.1:7890"
$env:HTTP_PROXY="http://127.0.0.1:7890"

# 2. 用 certifi 的 CA 包代替 Windows 证书库
$env:SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"

# 3. 用 HF 镜像（可选，有代理后可省略；代理不稳时备用）
$env:HF_ENDPOINT="https://hf-mirror.com"

# 4. 跑训练
python train.py
```

> 第 2 步只在你遇到 `ASN1: NOT_ENOUGH_DATA` 时才需要。第 1 步是国内网络必设的。

---

## 九、跑通训练与彻底离线化记录（2026-08-23）

> 与第八节不同：这一节的环境**已经装好**，记录的是「修运行期代码 bug → 切换 GPU → 绕开网络故障 → 彻底离线」的全过程。最终 `train.py` 在 GPU 上成功启动，且加载数据不再依赖任何网络。

### 9.1 运行期暴露的代码 bug（按 Traceback 顺序逐个击破）

报错是一层套一层的——修掉一个才会暴露下一个，所以要**严格按 Traceback 指出的位置修**，不要跳。

| 顺序 | 文件:行 | 现象 | 根因 | 修复 |
|---|---|---|---|---|
| 1 | train.py:109 | `BuilderConfig 'enit' not found` | opus_books 的子集名要求连字符 `en-it`，代码拼成了 `enit` | `f'{lang_src}-{lang_tgt}'` |
| 2 | train.py:95 | `'NoneType' object has no attribute 'token_to_id'` | `get_or_build_tokenizer` 创建了 `tokenizer` 却**忘了 `return`**，默认返回 None | 函数末尾补 `return tokenizer` |
| 3 | train.py:178 | `KeyError: 'encoder_input'` | dataset.py 返回的键用**空格** `"encoder input"`，train.py 取值用**下划线** `encoder_input` | 统一为下划线 |
| 4 | model.py:113 | `'torch.Size' object is not callable` | `key.shape(0)` 把属性 `shape` 当方法调用 | 改为 `key.shape[0]`（112 行本就是对的写法） |

**经验**：第 2、4 条都是「属性/返回值」类的低级笔误，肉眼难发现，但 Traceback 会精确定位。修完后用 `grep` 全文件搜一遍同类写法（如 `\.shape\(`），一次性清干净，避免跑到一半再炸。

### 9.2 切换到 GPU（代码零改动）

- 原环境是 `torch 2.0.1+cpu`（`pip install torch` 在 Windows 上默认装 CPU 版）。
- `train.py` 里 `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` 早已写好自动检测，**代码无需任何改动**，只需把 PyTorch 换成 CUDA 版。
- 关键坑：torch 2.0.1 **没有 cu121 轮子**（cu121 从 2.1.0 才有），所以要么装 `cu118`（保持 2.0.1），要么升到 `2.1.0 + cu121`。本次按 requirements.txt 锁版本的思路选了 **cu118 + 2.0.1**，改动最小。
  ```powershell
  pip uninstall torch torchvision torchaudio -y
  pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
  ```
- 官方源慢时用阿里云镜像：`-f https://mirrors.aliyun.com/pytorch-wheels/cu118/`。
- 验证：`python -c "import torch; print(torch.cuda.is_available())"` 输出 `True` 即成功，重跑后打印 `Using device cuda`。

### 9.3 网络故障的终极解法：彻底离线（本次最重要的经验）

**症状**：即使设了 `HTTPS_PROXY`、`HF_ENDPOINT=hf-mirror.com`、`HF_HUB_OFFLINE=1`，`load_dataset` 内部仍报 `SSLZeroReturnError: TLS/SSL connection has been closed (EOF)`。手动用 `requests.get(...)` 测试却都能返回 200。

**根因分析**（三条叠加）：
1. `load_dataset` 每次启动都要联网查一次数据集元信息（revision、文件列表），不查不放心用缓存。
2. 老版 `huggingface_hub`（0.19.3）的内部 session 与本地代理的 TLS 处理不兼容——这就是「手动 requests 通、库内部不通」的矛盾来源。
3. `HF_HUB_OFFLINE` / `HF_ENDPOINT` 在 `datasets` 2.15.0 的 `HfFileSystem` 这条路径上不完全生效，请求仍打向 `huggingface.co`。

**解决思路**：不再跟网络较劲。第一次运行时（代理恰好是通的）数据已经缓存到 `~/.cache/huggingface/datasets/opus_books/...`，于是用脚本直接把缓存的 arrow 文件读出来、转存到项目内，之后用 `load_from_disk` 加载——**从此完全不碰网络**。

具体做法：
1. 用 `Dataset.from_file()` 读取缓存里的 `opus_books-train.arrow`（注意：这个缓存目录只有 `dataset_info.json` + `.arrow`，没有 `state.json`，所以 `load_from_disk` 用不了，必须用 `from_file`）。
2. `save_to_disk` 到 `data/opus_books_en_it`。
3. `get_ds` 改为 `load_from_disk(Path(config['dataset_path']))`，`config.py` 增加 `"dataset_path": "data/opus_books_en_it"`。

**经验**：网络不稳时，与其反复调代理/镜像/环境变量，不如**一次性把数据导出成本地文件**（`save_to_disk`/`load_from_disk`），彻底解耦网络。这比任何代理配置都稳，也让训练可以在断网环境运行。

### 9.4 `seq_len` 不能随意调小

为了提速曾把 `seq_len` 从 350 降到 128，但 `dataset.py` 里句子加 `[SOS]`/`[EOS]` 后要 pad 到 `seq_len`，**句子 token 数一旦超过 `seq_len-2` 就抛 `Sentence is too long`**。本数据集最长句 309 token，`seq_len=128` 必崩，故改回 350。

**经验**：
- `seq_len` 的下限是「最长句 token 数 + 2」，调小前先确认数据分布（代码里本来就打印了 `Max length of source/target sentence`）。
- 调小 `seq_len` 是 **CPU 时代的提速手段**；换 GPU 后算力充足，不必牺牲它，用能容纳最长句的值即可。

### 9.5 本节沉淀的通用方法论

1. **修运行期错误跟着 Traceback 走**，一次修一层，修完用全文搜索清同类隐患。
2. **数据加载能离线就离线**：`save_to_disk`/`load_from_disk` 是对抗网络不稳定的终极手段。
3. **切 GPU 往往零代码改动**，核心是装对 CUDA 版 PyTorch（注意 torch 版本与 cu 轮子的对应关系）。
4. **调超参（如 `seq_len`）要看数据约束**，别只盯着速度。

