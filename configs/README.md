# Configs

The JSON files are the configuration snapshots for the paper experiments.

| File | Purpose |
|---|---|
| `mosi_binary_neg.json` | MOSI binary `neg_vs_nonneg` main config |
| `mosei_binary_neg.json` | MOSEI binary `neg_vs_nonneg` main config |
| `mosi_binary_pos.json` | MOSI binary `pos_vs_nonpos` control |
| `mosei_binary_pos.json` | MOSEI binary `pos_vs_nonpos` control |
| `mosei_binary_neg_frames.json` | MOSEI with optional key frames |
| `rtx5080_config.json` | Original three-class project config; not used for the binary paper table unless you change the task |

Important fields:

- `data.mosi_pkl` / `data.mosei_pkl`: data paths. They are relative to the repository root
  (for example `data/mosi.pkl`). Place the datasets as described in `data/README.md`.
- `data.frames_dir`: optional frames directory.
- `model.name`: `llava-hf/llava-1.5-7b-hf`.
- `model.hf_home`: default `~/.cache/huggingface`. Override it if your model cache is elsewhere.
- `model.hf_endpoint`: default `https://huggingface.co`; change it if you use a mirror.
- `lora.*`, `dpo.*`, `inference.*`: hyperparameters used for the paper (4-bit NF4, LoRA r=16,
  DPO beta=0.1, greedy inference, etc.).

The code resolves relative data paths against the repository root. Paths inside the code
and configs that referred to the author's machine have been replaced; do not expect a
different dataset filename to work without editing the config and `load_mosi()`.
