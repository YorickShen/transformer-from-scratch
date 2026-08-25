from pathlib import Path

def get_config():
    return{
        "batch_size": 8,
        "num_epochs": 15,
        "lr": 10**-4,
        # seq_len=350：超过该长度的句对会在 get_ds 里自动过滤（标准 MT 预处理），无需手动调整；
        # 若想保留更长的句子可上调此值（显存/耗时随之增加）。
        "seq_len": 350,
        "d_model": 512,
        "lang_src": "en",

        # ================= 语言对开关：下面两组只保留一组取消注释 =================
        # ---- 【原版】英→意：opus_books + WordLevel 词表 ----
        # 可直接复用已有 tokenizer_{en,it}.json 与 weights/tmodel_*.pt
        # "lang_tgt": "it",
        # "dataset_path": "data/opus_books_en_it",
        # "model_filename": "tmodel_",
        # "experiment_name": "runs/tmodel",
        # ---- 【新增】英→中：opus-100 + Byte-level BPE 词表 ----
        # 数据先用 export_dataset_en_zh.py 离线导出；权重/日志用独立命名，不覆盖英→意产物
        "lang_tgt": "zh",
        "dataset_path": "data/opus100_en_zh",
        "model_filename": "tmodel_zh_",
        "experiment_name": "runs/tmodel_zh",
        # ========================================================================

        # 目标语言属于 bpe_langs（无空格分隔的语言）时，整个语言对（源+目标）改用
        # Byte-level BPE，词表文件自动加 _bpe 后缀；否则走原 WordLevel 逻辑（一行未动）
        "bpe_langs": ["zh"],
        # BPE 词表大小上限（仅 BPE 语言对使用；模型维度自动跟随 tokenizer）
        "vocab_size": 32768,
        # 英→中数据源（供 export_dataset_en_zh.py 使用）
        "hf_dataset": "Helsinki-NLP/opus-100",
        "hf_subset": "en-zh",
        # 英→中训练集子采样上限（整数）。None=用全部(~100万句对)。
        # 当前 30000 ≈ 18 min/epoch（RTX 4060）；想要更多数据可上调（如 100000 ≈ 1h/epoch）。
        # 改动后需删除 data/ 重新导出。
        "max_samples": 30000,

        "model_folder":"weights",
        # 续训：从 weights/tmodel_zh_04.pt 继续（英→意方向请改回 None 或对应 epoch）
        "preload":"04",
        # WordLevel 词表文件名（英→意原版）；BPE 语言会自动存为 {0}_bpe.json，互不覆盖
        "tokenizer_file":"tokenizer_{0}.json",
    }


def get_weight_file_path(config, epoch:str):
    model_folder = config['model_folder']
    model_basename = config['model_filename']
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)
