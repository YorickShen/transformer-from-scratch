# Transformer from Scratch — 代码审查与工程排障报告

> **审查对象**：`config.py` / `dataset.py` / `model.py` / `train.py` / `.gitignore`
> **审查基线**：初版手写代码（含大量笔误级缺陷）→ 经 2026-08-22 / 08-23 两轮修复后，已在 GPU（RTX 4060）上完整训练 5 个 epoch
> **配套文档**：[`README.md`](README.md)（架构、成果与上手）
> **最近修订**：2026-08-24

---

## 0. 评级与状态标准

为保证全文口径一致，先定义两个维度：**严重级别**（问题有多坏）与**修复状态**（现在修没修）。

### 0.1 严重级别

| 级别 | 标识 | 判定标准 |
|---|---|---|
| 致命 | 🔴 | 程序无法运行：抛异常崩溃，或核心逻辑完全错误（训练无效） |
| 逻辑 | 🟠 | 能运行但结果错误/不严谨：统计口径错、初始化不合理、死代码、产物未隔离 |
| 规范 | 🟡 | 不影响正确性：命名拼写、代码风格、健壮性建议 |

### 0.2 修复状态

| 状态 | 标识 | 含义 |
|---|---|---|
| 已修复 | ✅ | 已修改代码并经运行验证（最终以 08-23 训练完整跑通 5 epoch 为验证依据） |
| 待修复 | ⏳ | 已定位并给出方案，尚未修改，或属可选优化 |

---

## 目录

- [1. 代码缺陷审查](#1-代码缺陷审查)（1.1 config / 1.2 dataset / 1.3 model / 1.4 train / 1.5 gitignore）
- [2. 缺陷统计与状态汇总](#2-缺陷统计与状态汇总)
- [3. 修复优先级建议](#3-修复优先级建议)
- [4. 修复与排障方法论](#4-修复与排障方法论)
- [附录 A. 依赖与环境排障（2026-08-22）](#附录-a-依赖与环境排障2026-08-22)
- [附录 B. 跑通训练与彻底离线化（2026-08-23）](#附录-b-跑通训练与彻底离线化2026-08-23)
- [附录 C. 修订历史](#附录-c-修订历史)

---

## 1. 代码缺陷审查

> 每条缺陷采用统一字段：**级别 / 状态 / 位置 / 问题 / 修复（或建议）**。位置为初版代码行号，仅作定位参考。

### 1.1 `config.py`

| 编号 | 级别 | 状态 | 位置 | 问题 | 修复 / 建议 |
|---|---|---|---|---|---|
| CFG-1 | 🔴 | ✅ | :22 | `config['model_basename']` 键不存在（实为 `model_filename`），调用即 `KeyError` | 改用 `config['model_filename']` |
| CFG-2 | 🔴 | ✅ | :24 | `Path('.' / folder / file)`：字符串不支持 `/`，`TypeError` | `Path('.') / folder / file` |
| CFG-3 | 🟡 | ⏳ | :15 | `tokenizer_file` 无目录前缀，产物散落根目录 | 建议加 `tokenizers/` 前缀 |

### 1.2 `dataset.py`

| 编号 | 级别 | 状态 | 位置 | 问题 | 修复 / 建议 |
|---|---|---|---|---|---|
| DS-1 | 🔴 | ✅ | :9–17 | `self.seq_len` 从未赋值，后续引用必 `AttributeError` | 补 `self.seq_len = seq_len` |
| DS-2 | 🔴 | ✅ | :18–20 | 一行叠加三错：`tokrn_to_id` 拼写错、`token_to_id` 误传列表、`torch.Tensor` 不支持 `dtype` | `torch.tensor(tokenizer.token_to_id('[SOS]'), dtype=torch.int64)` |
| DS-3 | 🔴 | ✅ | :31 | 目标端误用 `tokenizer_src.decode(...).ids`（分词器与方法均错） | `self.tokenizer_tgt.encode(tgt_text).ids` |
| DS-4 | 🟠 | ⏳ | :44/52/60 | `pad_token` 为张量却被 `[t]*n` 重复，新版 PyTorch 告警/报错 | `torch.full((n,), pad_id, ...)` 或直接存 int |
| DS-5 | 🟡 | ⏳ | :7 | 类名 `BillingualDataset` 拼写错（应 `Bilingual`） | 改名并同步 `train.py` import |
| DS-6 | 🟡 |  | :80 | `torch.ones(1, size, size,)` 尾部多余逗号 | 删除逗号 |
| DS-7 | 🔴 | ✅ | :70–71 | 返回键用空格 `"encoder input"`，`train.py` 用下划线取值 → `KeyError` | 统一为 `encoder_input` / `decoder_input` |

### 1.3 `model.py`

| 编号 | 级别 | 状态 | 位置 | 问题 | 修复 / 建议 |
|---|---|---|---|---|---|
| MD-1 | 🔴 | ✅ | :12 | `nn.embedding` 应为 `nn.Embedding` | 首字母大写 |
| MD-2 | 🔴 | ✅ | :51 | 构造函数误写 `__int__`，`__init__` 从未执行、参数全未创建 | 改 `__init__` |
| MD-3 | 🔴 | ✅ | :221 | `decode` 误调 `self.encoder`（签名不符，`TypeError`） | 改 `self.decoder` |
| MD-4 | 🔴 | ✅ | :223–224 | `project(self, s)` 却引用未定义的 `x`，`NameError` | `return self.projection_layer(s)` |
| MD-5 | 🔴 | ✅ | :112–114 | `shape(0)` 把 `torch.Size` 属性当方法；`tranpose` 拼写错 | `shape[0]` + `transpose` |
| MD-6 | 🔴 | ✅ | :126 | `super.__init__()` 缺调用括号 | `super().__init__()` |
| MD-7 | 🔴 | ✅ | :168 | `nn.Module([...])` 不可实例化列表 | `nn.ModuleList([...])` |
| MD-8 | 🔴 | ✅ | :255–256 | `nn.Module(encoder_blocks)` 同上 | `nn.ModuleList(...)` |
| MD-9 | 🟠 |  | :55 | LayerNorm `bias` 初始化为 ones（shift 应为 0），初始输出整体偏移 | `nn.Parameter(torch.zeros(1))` |
| MD-10 | 🟡 | ⏳ | :19/49/228 | 命名拼写：`PositionEncoding`/`LayerNomalization`/`bulid_transformer` | 改为惯用名并同步 import |
| MD-11 | 🟡 | ⏳ | :93 | `attention` 签名缺类型注解、逗号后无空格 | 风格修正 |

### 1.4 `train.py`

| 编号 | 级别 | 状态 | 位置 | 问题 | 修复 / 建议 |
|---|---|---|---|---|---|
| TR-1 | 🔴 | ✅ | :161 | `config['period']` 键不存在（实为 `preload`） | 改 `config['preload']` |
| TR-2 | 🔴 | ✅ | :118 | `random_split(train_ds_size, val_ds_size)` 签名全错 | `random_split(ds_raw, [tr, va])` |
| TR-3 | 🔴 | ✅ | :184 | `model.project(decoder_mask)` 传错参数（应传隐状态） | 传 `decoder_output` |
| TR-4 | 🔴 | ✅ | :92 | `item['translation'](lang)` 把 dict 当函数调用 | `item['translation'][lang]` |
| TR-5 | 🔴 | ✅ | :73 | `model_out.batch()` 非张量方法 | `model_out.detach().cpu().numpy()` |
| TR-6 | 🟠 |  | :131 | 统计 `max_len_tgt` 误用 `tokenizer_src`，口径错误 | 改 `tokenizer_tgt` |
| TR-7 | 🟠 |  | :50/207 | `global_state` 形参为死代码（内部未使用） | 删除或接入 TensorBoard |
| TR-8 | 🔴 | ✅ | :95–107 | `get_or_build_tokenizer` 缺 `return`，返回 None | 函数末尾补 `return tokenizer` |
| TR-9 | 🔴 | ✅ | :109 | opus_books 子集名拼成 `enit`（应为 `en-it`） | `f'{lang_src}-{lang_tgt}'` |
| TR-10 | 🟡 |  | :176 | `batch_iterater` 拼写错（应 `iterator`） | 改名 |
| TR-11 | 🟡 | ⏳ | :50/85 | `num_examples=2` 验证样本过少，不反映真实质量 | 可配置或跑全量 |
| TR-12 | 🟡 | ⏳ | :167 | `torch.load` 缺 `weights_only`，PyTorch≥2.6 可能告警/失败 | 显式 `weights_only=False` |
| TR-13 | 🔴 | ✅ | :211 | 保存前 `weights/` 不存在 → `RuntimeError` | `Path(...).parent.mkdir(parents=True, exist_ok=True)` |

### 1.5 `.gitignore`

| 编号 | 级别 | 状态 | 问题 | 修复 / 建议 |
|---|---|---|---|---|
| GI-1 | 🟠 | ✅ | 未忽略训练产物 `weights/` `runs/` `data/` `tokenizer_*.json` | 已补充忽略规则 |
| GI-2 | 🟡 |  | `__pycache__/` 已忽略但仍被跟踪（先提交后忽略） | `git rm -r --cached __pycache__` |

---

## 2. 缺陷统计与状态汇总

按级别 × 状态统计（共 36 处）：

| 级别 | 总数 | ✅ 已修复 | ⏳ 待修复 |
|---|---|---|---|
| 🔴 致命 | 22 | 22 | 0 |
| 🟠 逻辑 | 5 | 1 | 4 |
| 🟡 规范 | 9 | 0 | 9 |
| **合计** | **36** | **23** | **13** |

**结论**：全部 22 处致命错误已清零，这是训练能完整跑通的前提；剩余 13 处均为逻辑/规范类，不影响当前正确性，可按优先级渐进清理。

按文件分布：

| 文件 | 🔴 | 🟠 | 🟡 | 合计 |
|---|---|---|---|---|
| config.py | 2 | 0 | 1 | 3 |
| dataset.py | 4 | 1 | 2 | 7 |
| model.py | 8 | 1 | 2 | 11 |
| train.py | 8 | 2 | 3 | 13 |
| .gitignore | 0 | 1 | 1 | 2 |

---

## 3. 修复优先级建议

1. **🔴 致命（已全部完成）**：这是「能否运行」的分水岭。初版代码在 `dataset.py` 的 `self.seq_len`/`tokrn_to_id` 处即崩溃，根本到不了训练。
2. **🟠 逻辑（建议下一批）**：优先 `TR-3`/`MD-3` 这类「绕过崩溃也会让训练无效」的核心逻辑（已修），再清理 `MD-9`（bias 初始化）、`TR-6`（统计口径）、`TR-7`（死代码）。
3. **🟡 规范（可集中一次性清理）**：`build_transformer` / `BilingualDataset` / `LayerNormalization` / `PositionalEncoding` 等拼写，注意**改名时同步 `train.py` 的 import**，否则 `ImportError`。
4. **工程隔离**：训练产物（`weights/` `runs/` `data/` `tokenizer_*.json`）必须进 `.gitignore`，避免误提交大文件（已完成，呼应 minimind 仓库踩过的坑）。

---

## 4. 修复与排障方法论

1. **跟 Traceback 走，一次修一层**：运行期报错是嵌套的，修掉一个才暴露下一个；严格按 Traceback 定位，不跳层。
2. **修完用全文搜索清同类隐患**：如修 `shape(0)` 后 `grep '\.shape\('` 全库扫描，避免同类笔误残留。
3. **数据加载能离线就离线**：`save_to_disk`/`load_from_disk` 是对抗网络不稳定的终极手段（见附录 B.3）。
4. **切 GPU 往往零代码改动**：核心是装对 CUDA 版 PyTorch，注意 torch 版本与 cu 轮子的对应关系（见附录 B.2）。
5. **超参受数据约束**：如 `seq_len` 下限 = 最长句 token 数 + 2，调参前先看数据分布（见附录 B.4）。

---

## 附录 A. 依赖与环境排障（2026-08-22）

> 非代码 bug，而是 `requirements.txt` 只锁核心包、未锁**传递依赖**，pip 拉到新版下游导致的不兼容链。

### A.1 问题链（按出现顺序）

| # | 报错 | 根因 | 修复 |
|---|---|---|---|
| 1 | `ImportError: cannot import name 'HfFolder'` | `datasets==2.15.0` 依赖 `HfFolder`，新版 hub（≥0.27）已移除 | `huggingface_hub==0.19.3` |
| 2 | `ssl.SSLError: [ASN1: NOT_ENOUGH_DATA]` | `aiohttp≥3.10` 导入期建 SSL 上下文、读 Windows 证书库失败 | `aiohttp==3.9.5` + `certifi==2024.2.2` |
| 3 | NumPy 1.x 模块跑在 NumPy 2.0.2 | torch 2.0.1 用 NumPy 1.x 编译 | `numpy<2` |
| 4 | `SSLZeroReturnError: ... closed (EOF)` | 非证书问题，系 GFW 对 HF 域名的 SNI 重置 | 设 `HTTPS_PROXY` 走本地代理 |

### A.2 requirements.txt 新增约束

```txt
huggingface_hub==0.19.3   # datasets 2.15.0 同代依赖，新版移除 HfFolder
aiohttp==3.9.5            # ≥3.10 导入期建 SSL 上下文，Windows 证书库会崩
aiosignal==1.3.1          # aiohttp 传递依赖，固定防漂移
frozenlist==1.4.1
multidict==6.0.4
yarl==1.9.3
async-timeout==4.0.3
certifi==2024.2.2         # 用 certifi CA 包绕过 Windows 证书库
numpy<2                   # torch 2.0.1 用 NumPy 1.x 编译
```

### A.3 经验：为何要「过度固定」

对锁旧版核心包的项目，**传递依赖必须一起固定**，否则复现必踩「核心包没变、环境变了」的坑。两种方式：① 手动加约束（本次，保持可读）；② `pip freeze > requirements.lock` 全量快照（适合锁死，可读性差）。

### A.4 国内复现启动清单

```powershell
$env:HTTPS_PROXY="http://127.0.0.1:7890"   # 走本地代理（端口按代理软件改）
$env:HTTP_PROXY="http://127.0.0.1:7890"
$env:SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"  # 仅 ASN1 报错时需要
$env:HF_ENDPOINT="https://hf-mirror.com"   # 可选镜像
python train.py
```

---

## 附录 B. 跑通训练与彻底离线化（2026-08-23）

> 环境已装好，记录「修运行期 bug → 切 GPU → 绕开网络 → 彻底离线」全过程。

### B.1 运行期 bug 链（Traceback 顺序）

| 序 | 位置 | 现象 | 根因 | 修复 |
|---|---|---|---|---|
| 1 | train.py:109 | `BuilderConfig 'enit' not found` | 子集名需连字符 | `f'{src}-{tgt}'` |
| 2 | train.py:95 | `NoneType ... token_to_id` | 缺 `return` | 补 `return tokenizer` |
| 3 | train.py:178 | `KeyError: 'encoder_input'` | 键空格/下划线不一致 | 统一下划线 |
| 4 | model.py:113 | `'torch.Size' object is not callable` | `shape(0)` 属性当方法 | `shape[0]` |

### B.2 切 GPU（零代码改动）

- 原为 `torch 2.0.1+cpu`；`device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` 已写好自动检测。
- 关键：torch 2.0.1 **无 cu121 轮子**（cu121 自 2.1.0 起），故选 **cu118 + 2.0.1**（改动最小）。
  ```powershell
  pip uninstall torch torchvision torchaudio -y
  pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
  ```
- 验证：`torch.cuda.is_available()` 为 `True`，重跑打印 `Using device cuda`。

### B.3 网络故障终极解法：彻底离线

- **症状**：代理/镜像/`HF_HUB_OFFLINE` 均无效，`load_dataset` 仍报 `SSLZeroReturnError`；但手动 `requests.get` 返回 200。
- **根因**：① `load_dataset` 每次启动联网查元信息；② 老版 hub 内部 session 与代理 TLS 不兼容；③ `HF_HUB_OFFLINE`/`HF_ENDPOINT` 在 `HfFileSystem` 路径不完全生效。
- **解法**：首次缓存的 arrow 用 `Dataset.from_file()` 读出（该缓存无 `state.json`，`load_from_disk` 不可用），`save_to_disk` 到 `data/opus_books_en_it`，`get_ds` 改 `load_from_disk`，从此不碰网络。

### B.4 `seq_len` 约束

- 曾降 `seq_len` 至 128 提速，但最长句 309 token > 128-2，触发 `Sentence is too long`，改回 350。
- 经验：`seq_len` 下限 = 最长句 token 数 + 2；调小是 CPU 时代手段，GPU 时代不必牺牲。

---

## 附录 C. 修订历史

| 日期 | 内容 |
|---|---|
| 2026-08-22 | 初版审查：识别 36 处缺陷；记录依赖/环境排障（附录 A） |
| 2026-08-23 | 修复全部 22 处致命错误；切 GPU；数据离线化；训练跑通 5 epoch（附录 B） |
| 2026-08-24 | 文档规范化重构：统一评级/状态标准、缺陷统计矩阵、方法论、修订历史；核实各缺陷当前状态 |
