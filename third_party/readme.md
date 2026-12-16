# Third-party code

The MMIM baseline uses the official MMSA codebase (v2.2.1 in the paper). It is not
redistributed here; install / clone it separately and tell the wrapper where it is.

## MMSA

```powershell
git clone https://github.com/thuiar/MMSA.git third_party/MMSA-master
cd third_party/MMSA-master
# checkout the MMSA v2.2.1 commit/tag used for the paper
```

The wrapper `scripts/run_mmim_mmsa.py` expects MMSA's `src` directory at
`third_party/MMSA-master/src` by default. Override it with `MMSA_SRC`:

```powershell
$env:MMSA_SRC = "D:/path/to/MMSA-master/src"
$env:MSA_DATA_DIR = "D:/path/to/data"
$env:MMIM_DATASET = "mosi"
$env:MMIM_SEED = "1111"
$env:MMIM_EPOCHS = "10"
python scripts/run_mmim_mmsa.py
```

`mmsa_stub/` contains tiny compatibility shims for `easydict`, `pynvml`, and
`pytorch_transformers`; the runner adds it to `sys.path` via `MMSA_STUB`
(default `third_party/mmsa_stub`). Prefer installing the real packages when possible.

The MMIM checkpoint and logs are written under `runs/mmim/` by default. The
per-sample selective baseline is `src/mmim_selective.py`.
