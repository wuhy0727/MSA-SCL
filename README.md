# MSA-SCL: Code and reproducibility package

Code for the paper:

> **Does LLM Self-Correction Survive Calibration? A Benchmark on Multimodal Sentiment Analysis**

This is a code-only snapshot of the experiments. Raw data, model weights, and
generated predictions are not included. The main paper results can be reproduced
from the public CMU-MOSI / CMU-MOSEI MMSA-format features plus the model
checkpoints described below.

The benchmark studies binary `neg_vs_nonneg` sentiment on MOSI and MOSEI with:

- single-turn LLaVA-1.5-7B (G1), a neutral second round (G2), and a confidence
  gate plus external MulT-style arbitration (G3);
- LoRA SFT and DPO on training labels;
- fine-tuned BERT, a MulT-style feature expert, and official MMIM (MMSA v2.2.1);
- valid-selected thresholding for selective prediction (`risk <= 10%`), with
  full-coverage accuracy, ECE, risk-coverage curves, and paired McNemar tests.

## Repository layout

```text
.
├── train.py, test.py, ablation.py   # main experiment drivers
├── configs/                         # experiment configs (JSON)
├── src/                             # model, data, metrics, inference, selective baselines
├── demo/                            # SFT control and token-layout diagnostics
├── figures/                         # paper figures + figure generator + aggregate CSVs
├── scripts/run_mmim_mmsa.py         # portable wrapper for the external MMSA/MMIM baseline
├── docs/RESULTS.md                  # reference numbers and significance tests
├── data/README.md                   # required data layout (raw data not included)
├── third_party/README.md            # MMSA setup; tiny compatibility stubs are included
├── requirements.txt
└── .gitignore
```

`src/` is the consolidated source tree used for the paper. It contains the
original project modules plus the IJCNN-specific selective/cascade/fusion/
risk-curve/statistics scripts. `demo/sft_control.py` is the ordinary SFT control
that tests whether the DPO gain is simply label supervision.

## Requirements

We ran the experiments on Windows 11 with Python 3.10, CUDA 12.8, and an NVIDIA
GPU with 16 GB memory. LLaVA-1.5-7B is loaded in 4-bit NF4 with LoRA adapters.
The DPO training peak was about 8.2 GB; LLaVA inference about 6.6 GB.

```powershell
conda create -n SCL python=3.10 -y
conda activate SCL
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

On Windows, `bitsandbytes` needs a CUDA 12.8-compatible wheel. The pinned
versions in `requirements.txt` are the versions used for the paper; newer
library versions may give small numerical differences.

## 1. Data and models

### Data

Raw data are **not** redistributed. Put the MMSA-format feature pickles at:

```text
data/mosi.pkl
data/mosei.pkl
```

The pickles must contain the standard speaker-independent splits and the fields
described in `data/README.md` (MOSI: 1,284/229/686, text 768-d, audio 5-d,
vision 20-d; MOSEI: 16,326/1,871/4,659, audio 74-d, vision 35-d; aligned-50).
The source datasets and the MMSA toolkit have their own licenses and terms of use.

Optional key-frame directories (`data/frames/`, `data/frames_mosei/`) are only
needed for the `--use_frames` experiments. The main binary results in the paper
use the text prompt for LLaVA and the feature expert for audio/visual features.

### Models

- LLaVA-1.5-7B: `llava-hf/llava-1.5-7b-hf`, loaded automatically by
  `transformers`. The configs use `~/.cache/huggingface` by default. Set
  `model.hf_endpoint` to a mirror or pre-download the model if needed.
- BERT: `bert-base-uncased`, downloaded during `src/text_baseline.py`.
- MMIM: the official MMSA codebase is required. See `third_party/README.md`;
  the included `scripts/run_mmim_mmsa.py` is a portable wrapper.
- LoRA/DPO adapters and the MulT-style baseline checkpoints are produced by the
  commands below and are intentionally ignored by Git.

## 2. End-to-end experiment commands

Run from the repository root with `conda activate SCL`. The examples below use
MOSI; replace `mosi` with `mosei` and the corresponding config for MOSEI.

### 2.1 Baseline, G1, G2, G3, DPO and G4

`train.py` runs the phase-0 MulT-style baseline, the G1 valid calibration split,
G2 training-set inference, DPO, and G4 test evaluation.

```powershell
python train.py --config configs\mosi_binary_neg.json --name mosi_train
```

This creates a timestamped directory under `runs\YYYY-MM-DD\..._train_mosi_train\`.
Let `TRAIN_RUN` be that directory. Then run the test groups:

```powershell
python test.py --config configs\mosi_binary_neg.json --train_run "<TRAIN_RUN>" --name mosi_test
```

`test.py` uses the baseline checkpoint (`baseline\seed0.pt`), the DPO adapter,
and `outputs\G1_valid.json` from the training run. It produces per-group JSON
outputs and metrics under the new test run. The G3/G3' gate outputs are derived
from G1/G2 using the external arbiter; the test split must be evaluated once
after all choices are made on valid.

For the two-round/cascade table, the branch-specific valid outputs can also be
generated directly:

```powershell
python src\run_inference.py --config configs\mosei_binary_neg.json --group G2 --split valid --out runs\mosei_g2_valid\G2_valid.json
python src\posthoc_gate.py --config configs\mosei_binary_neg.json --g2_output runs\mosei_g2_valid\G2_valid.json --out_prefix runs\mosei_g2_valid\ --split valid --arbiter_ckpt "<TRAIN_RUN>\baseline\seed0.pt" --calib_from "<TRAIN_RUN>\outputs\G1_valid.json"
```

Use `--split test` for the corresponding test output. For MOSEI the paper used
`configs\mosei_binary_neg.json`; the checkpoint and calibration paths are the
ones produced by `train.py` for that dataset.

### 2.2 Ordinary SFT control

The paper's SFT baseline uses the same training statements and correct labels as
the DPO run but plain supervised fine-tuning.

```powershell
python demo\sft_control.py --config configs\mosi_binary_neg.json --train_run "<TRAIN_RUN>" --ref_test "<TEST_RUN>" --source pairs --name mosi_sft
```

The parameter `--source pairs` uses the chosen answers of the exact DPO pairs
(906 MOSI statements; for MOSEI the script takes the same from that training
run). `--source all` uses all training statements. The default layout is
`standard`; use `--layout dpo` only for the historical test-time layout probe.
The SFT test evaluation uses the new full-string class-posterior confidence.

### 2.3 BERT and the MulT-style expert

```powershell
python src\text_baseline.py --config configs\mosi_binary_neg.json --seeds 0 1 --name ijcnn_bert_mosi
python src\expert_selective.py --config configs\mosi_binary_neg.json --ckpts "<TRAIN_RUN>\baseline\seed0.pt" "<TRAIN_RUN>\baseline\seed1.pt" --out_dir runs\expert_selective_mosi --target_risk 0.10 --name expert_mosi
```

`text_baseline.py` trains a BERT classifier on the raw text; `expert_selective.py`
reads the two phase-0 feature-expert checkpoints and fits the valid-selected
risk/coverage threshold.

### 2.4 MMIM

Clone MMSA v2.2.1 under `third_party/MMSA-master` (see `third_party/README.md`),
then run the wrapper:

```powershell
$env:MSA_DATA_DIR = (Join-Path (Get-Location) "data")
$env:MMIM_DATASET = "mosi"
$env:MMIM_SEED = "1111"
$env:MMIM_EPOCHS = "10"
python scripts\run_mmim_mmsa.py
```

Run seeds `1111 1112 1113` for the paper's three-seed MMIM mean. The trained
checkpoint is under `runs/mmim/saved_models/`; the per-sample selective baseline
is:

```powershell
python src\mmim_selective.py --dataset mosi --model_path "runs\mmim\saved_models\mmim-mosi.pth" --target_risk 0.10 --out_dir runs\mmim_selective_mosi --name mmim_selective_mosi
```

The confidence used for MMIM is `|regression prediction|`, not a calibrated
probability; it is used only for ranking and coverage-risk analysis.

### 2.5 Selective thresholds, cascade and fusion

After producing G1/G2 and adapter outputs, apply valid-selected thresholds.
`src/single_selective.py` handles G1/G2/SFT/DPO per-sample outputs; the field is
`I` for a single answer and `R` for the second-round answer:

```powershell
python src\single_selective.py --valid "<VALID_JSON>" --test "<TEST_JSON>" --field I --target_risk 0.10 --out_dir runs\mosi_sft_selective --name mosi_sft
python src\selective_probs.py --valid "<VALID_JSON>" --test "<TEST_JSON>" --target_risk 0.10 --out_dir runs\mosi_bert_selective --name mosi_bert
```

The feature expert uses `expert_selective.py`; BERT probability outputs use
`selective_probs.py`. The cascade and fusion baselines are:

```powershell
python src\cascade_selective.py --config configs\mosi_binary_neg.json --ckpt "<TRAIN_RUN>\baseline\seed0.pt" --llm_valid "<G1_VALID_JSON>" --llm_test "<G1_TEST_JSON>" --out_dir runs\cascade_fusion_mosi --name cascade_fusion_mosi

python src\selective_fusion_baselines.py --bert_valid "<BERT_VALID_JSON>" --bert_test "<BERT_TEST_JSON>" --expert_valid "<EXPERT_VALID_JSON>" --expert_test "<EXPERT_TEST_JSON>" --target_risk 0.10 --out_dir runs\bert_expert_fusion_mosi --name bert_expert_fusion_mosi
```

### 2.6 Statistics and figures

After you have the per-sample outputs for G1/G2/G3/SFT/DPO/BERT/MulT, set the
`SPECS` dictionaries at the top of `src/stats_benchmark.py` and
`src/risk_coverage_curves.py` to your own run paths (the checked-in paths mirror
the run layout used for the paper). Then:

```powershell
python src\stats_benchmark.py --out_dir runs\stats
python src\risk_coverage_curves.py --out_dir runs\risk_curves
```

Figure generation uses the aggregate CSVs shipped in `figures/data/`:

```powershell
python figures\make_python_figures.py
```

The aggregate CSVs are not raw test data; they reproduce the plotted curves and
bars from the paper. The figure generator requires `matplotlib`, which is listed
in `requirements.txt`.

## 3. What to check after reproduction

The reference numbers are in [`docs/RESULTS.md`](docs/RESULTS.md). The important
qualitative checks are:

- G2 is worse than G1 under the neutral prompt; the exact McNemar tests are
  significant on both datasets.
- G3 cannot satisfy the valid 10% risk target at any gate threshold; its natural
  operating point is reported separately.
- SFT and BERT are strong selective baselines; the feature expert is also strong
  but is not the best selective model on both datasets.
- The expert→LLM cascade and probability-fusion variants increase coverage but
  exceed the 10% test risk target.
- DPO is close to SFT and is not significantly better on either dataset.

## 4. Notes and limitations

- This repository is a code snapshot, not a full data release. The test splits
  and per-sample predictions are not included.
- The LLaVA groups use a single base model and greedy decoding, so they are
  deterministic; the reported multi-seed variability is for the supervised and
  feature baselines.
- Model and library updates can change results slightly. The paper's checkpoints
  and exact run directories are not included.
- If you use a mirror or a pre-downloaded cache, set `model.hf_endpoint` and
  `model.hf_home` in the configs, or set `HF_HOME` / `HF_ENDPOINT` in the environment.
- Do not tune thresholds on the test split. The scripts in this repository select
  thresholds on valid and report test once.
- Add a license of your choice before making the repository public; none is
  included in this snapshot. Data and model licenses remain those of their
  original providers.

## 5. Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{msa_scl_ijcnn,
  title = {Does LLM Self-Correction Survive Calibration? A Benchmark on Multimodal Sentiment Analysis},
  author = {TODO},
  booktitle = {International Joint Conference on Neural Networks (IJCNN)},
  year = {2026}
}
```

Update the author list and venue/year once the paper is finalized.
