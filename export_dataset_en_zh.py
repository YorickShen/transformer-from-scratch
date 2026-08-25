"""一次性导出英→中平行语料为本地离线数据集。

与项目原有的离线化设计一致（README 踩坑 §3）：先联网下载一次，
用 save_to_disk 落到 config['dataset_path']，之后 train.py 里的
get_ds() 只用 load_from_disk，训练全程不再碰网络。

用法：
    python export_dataset_en_zh.py

说明：
    - 数据源：Helsinki-NLP/opus-100 的 en-zh 子集（约 100 万句对），
      其 schema 与原 opus_books 完全相同：{'translation': {'en':..., 'zh':...}}，
      因此 dataset.py / train.py 的读取逻辑无需任何改动。
    - 如需子采样（单卡快速迭代），先把 config.py 的 "max_samples" 改成整数
      （如 100000）再运行本脚本。
    - 国内网络可在运行前设置镜像端点（如无法直连 Hugging Face）：
          set HF_ENDPOINT=https://hf-mirror.com        (Windows PowerShell/CMD)
"""

from pathlib import Path

from datasets import load_dataset

from config import get_config


def main():
    config = get_config()
    dataset_path = Path(config['dataset_path'])

    if dataset_path.exists():
        print(f"[skip] {dataset_path} 已存在。如需重新导出，请先删除该目录。")
        return

    print(f"[1/3] 下载 {config['hf_dataset']} ({config['hf_subset']}) train split ...")
    ds = load_dataset(config['hf_dataset'], config['hf_subset'], split='train')
    print(f"      原始句对数: {len(ds)}")

    max_samples = config.get('max_samples')
    if max_samples and len(ds) > max_samples:
        print(f"[2/3] 子采样前 {max_samples} 句对 ...")
        ds = ds.select(range(max_samples))
    else:
        print("[2/3] max_samples 未设置，保留全部句对。")

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[3/3] save_to_disk -> {dataset_path}")
    ds.save_to_disk(str(dataset_path))
    print(f"完成：{len(ds)} 个英中句对已离线导出。")


if __name__ == '__main__':
    main()
