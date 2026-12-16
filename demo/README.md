# Control scripts

These scripts use the modules in `../src` and are part of the paper's analysis.

- `sft_control.py`: ordinary supervised fine-tuning (SFT) on the same statements
  and correct labels used by DPO. This is the control that tests whether the DPO
  gain is simply label supervision. `--source pairs` uses the chosen answers of
  the DPO pairs; `--source all` uses all training statements.
- `eval_layout.py`: evaluates an existing LoRA adapter (or the base model) under
  a chosen token layout at inference time. The main paper uses the matched layout
  (`standard`); this script is for the historical layout probe.
- `_check_pairs.py`: inspects tokenization and the composition of a saved
  preference-pair file.

Run from the repository root with the environment configured:

```powershell
python demo\sft_control.py --config configs\mosi_binary_neg.json ^
  --train_run "<TRAIN_RUN>" --ref_test "<TEST_RUN>" --source pairs --name mosi_sft

python demo\eval_layout.py --config configs\mosi_binary_neg.json ^
  --adapter "<ADAPTER_DIR>" --layout standard --name layout_check

python demo\_check_pairs.py configs\mosi_binary_neg.json "<PAIRS_JSON>"
```

`--train_run` is the output directory of `train.py`; `--ref_test` is the
corresponding output directory of `test.py`. The scripts write timestamped
`runs/..._demo_...` directories, so they do not replace the main training runs.
