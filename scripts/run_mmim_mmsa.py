"""Run the official MMIM baseline through the external MMSA codebase.

The MMSA code is not redistributed here. Clone MMSA v2.2.1 and expose its `src`
directory (or place it at `third_party/MMSA-master/src`). The data pickle must
be in the MMSA format under `data/`.

Environment variables:
    MMSA_SRC       path to MMSA-master/src (default: third_party/MMSA-master/src)
    MMSA_STUB      path to the compatibility stubs (default: third_party/mmsa_stub)
    MSA_DATA_DIR   directory containing mosi.pkl / mosei.pkl (default: data)
    MSA_RUN_DIR    output root for checkpoints/logs/results (default: runs/mmim)
    MMIM_DATASET   mosi or mosei (default: mosi)
    MMIM_SEED      random seed (default: 1111)
    MMIM_EPOCHS    training epochs (default: 10)
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MMSA_SRC = os.environ.get("MMSA_SRC", os.path.join(ROOT, "third_party", "MMSA-master", "src"))
MMSA_STUB = os.environ.get("MMSA_STUB", os.path.join(ROOT, "third_party", "mmsa_stub"))
DATA_DIR = os.environ.get("MSA_DATA_DIR", os.path.join(ROOT, "data"))
RUN_DIR = os.environ.get("MSA_RUN_DIR", os.path.join(ROOT, "runs", "mmim"))

sys.path.insert(0, MMSA_SRC)
sys.path.insert(0, MMSA_STUB)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main():
    from MMSA import get_config_regression, MMSA_run

    epochs = int(os.environ.get("MMIM_EPOCHS", "10"))
    seed = int(os.environ.get("MMIM_SEED", "1111"))
    dataset = os.environ.get("MMIM_DATASET", "mosi").lower()
    if dataset == "mosi":
        feat_path = os.path.join(DATA_DIR, "mosi.pkl")
        dims = [768, 5, 20]
        train_samples = 1284
    elif dataset == "mosei":
        feat_path = os.path.join(DATA_DIR, "mosei.pkl")
        dims = [768, 74, 35]
        train_samples = 16326
    else:
        raise ValueError("MMIM_DATASET must be mosi or mosei")

    cfg = get_config_regression("mmim", dataset)
    cfg.update(dict(
        featurePath=feat_path,
        need_data_aligned=True,
        need_model_aligned=False,
        seq_lens=[50, 50, 50],
        feature_dims=dims,
        use_bert=True,
        use_finetune=True,
        pretrained="bert-base-uncased",
        batch_size=32,
        early_stop=3,
        max_epochs=epochs,
        contrast=True,
        dataset_name=dataset,
        model_name="mmim",
        train_samples=train_samples,
        grad_clip=1.0,
        lr_main=0.001,
        lr_bert=5e-5,
    ))
    print("config:", {k: cfg.get(k) for k in ("featurePath", "need_data_aligned", "seq_lens",
                                              "feature_dims", "use_bert", "use_finetune",
                                              "max_epochs", "early_stop", "batch_size")})
    os.makedirs(RUN_DIR, exist_ok=True)
    t0 = time.time()
    res = MMSA_run(
        "mmim", dataset, config=cfg, seeds=[seed], gpu_ids=[0], num_workers=0,
        verbose_level=1,
        model_save_dir=os.path.join(RUN_DIR, "saved_models"),
        res_save_dir=os.path.join(RUN_DIR, "results"),
        log_dir=os.path.join(RUN_DIR, "logs"),
    )
    print("RESULT", res)
    print("elapsed", time.time() - t0)


if __name__ == "__main__":
    main()
