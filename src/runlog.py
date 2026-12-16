"""Dated run archive for train.py / test.py / ablation.py.

Every invocation creates
    runs/YYYY-MM-DD/HHMMSS_<stage>[_<name>]/
        config.json   resolved config snapshot (all hyper-parameters)
        args.json     command-line arguments of this invocation
        env.json      python / torch / cuda / gpu / driver / package versions
        log.txt       full console log
        ...           stage outputs (baseline/, outputs/, dpo_adapter*/, summary.md)
        run.json      manifest: status, start/finish time, duration, key metrics
plus, per day,
    runs/YYYY-MM-DD/index.csv     one row per run
    runs/YYYY-MM-DD/summary.md   key metrics of every run of that day
and a pointer runs/latest_<stage>.txt so test / ablation can find the newest training run.
"""
import csv
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime

from utils import load_config, load_json, project_path, save_json


class _Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.stdout, self.stderr = sys.stdout, sys.stderr

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def collect_env():
    import importlib
    import torch
    env = dict(platform=platform.platform(), python=sys.version.split()[0], torch=torch.__version__,
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpus=[], driver=None, packages={})
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        try:
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    for p in ["transformers", "peft", "trl", "bitsandbytes", "accelerate", "numpy", "scipy", "sklearn", "datasets"]:
        try:
            env["packages"][p] = importlib.import_module(p).__version__
        except Exception:
            env["packages"][p] = None
    return env


def latest_run(stage):
    """Most recent run directory of a stage: pointer file first, then a scan of runs/."""
    p = project_path(f"runs/latest_{stage}.txt")
    if os.path.exists(p):
        d = open(p, encoding="utf-8").read().strip()
        if d and os.path.isdir(d):
            return d
    root = project_path("runs")
    if os.path.isdir(root):
        for date in sorted((x for x in os.listdir(root) if os.path.isdir(os.path.join(root, x))), reverse=True):
            dd = os.path.join(root, date)
            for name in sorted(os.listdir(dd), reverse=True):
                if f"_{stage}" in name and os.path.isdir(os.path.join(dd, name)):
                    return os.path.join(dd, name)
    return None


def setting_mismatches(cfg, train_dir):
    """Compare the evaluation config with the config of the training run whose models will be evaluated.
    Returns a list of differences (empty = consistent). Training runs without config.json are the original
    3-class models in logs/ and are compared with the default config.
    Prevents the failure of 2026-12-12, where a 3-class test silently loaded binary-class models."""
    tp = os.path.join(train_dir, "config.json") if train_dir else ""
    tcfg = load_json(tp) if tp and os.path.exists(tp) else load_config()
    out = []
    for k in ("mosi_pkl", "binary_task", "num_classes", "label_names"):
        a, b = cfg["data"].get(k), tcfg["data"].get(k)
        if k == "mosi_pkl" and a and b:
            a, b = (os.path.normcase(os.path.normpath(x)) for x in (a, b))
        if a != b:
            out.append(f"{k}: 本次={a} 训练={b}")
    return out


def carry_over_partials(src_run, dst_outputs):
    """Copy the saved inference progress (*.partial files) of an interrupted run into the outputs of a new run.
    Each partial file is only used when its samples and settings match the new run (checked by PartialState).
    Returns the number of files copied."""
    src = os.path.join(os.path.abspath(src_run), "outputs")
    n = 0
    if os.path.isdir(src):
        os.makedirs(dst_outputs, exist_ok=True)
        for f in os.listdir(src):
            if f.endswith(".partial"):
                shutil.copy2(os.path.join(src, f), os.path.join(dst_outputs, f))
                n += 1
    return n


def _update_day_index(date):
    day_dir = project_path(os.path.join("runs", date))
    runs = []
    for name in sorted(os.listdir(day_dir)):
        rp = os.path.join(day_dir, name, "run.json")
        if os.path.exists(rp):
            from utils import load_json
            runs.append(load_json(rp))
    cols = ["started_at", "stage", "name", "status", "duration_s", "metrics", "dir"]
    with open(os.path.join(day_dir, "index.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in runs:
            w.writerow([r.get("started_at"), r.get("stage"), r.get("name"), r.get("status"), r.get("duration_s"),
                        "; ".join(f"{k}={v}" for k, v in (r.get("metrics") or {}).items()), r.get("dir")])
    lines = [f"# MSA-SCL 运行记录 {date}", "", "| 开始时间 | 阶段 | 名称 | 状态 | 耗时(s) | 关键指标 | 目录 |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        m = "; ".join(f"{k}={v}" for k, v in (r.get("metrics") or {}).items())
        lines.append(f"| {r.get('started_at')} | {r.get('stage')} | {r.get('name') or '-'} | {r.get('status')} | "
                     f"{r.get('duration_s')} | {m} | {os.path.basename(r.get('dir', ''))} |")
    with open(os.path.join(day_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class Run:
    def __init__(self, stage, name=None, cfg=None, args=None):
        now = datetime.now()
        self.stage, self.name = stage, name
        self.date, self.stamp = now.strftime("%Y-%m-%d"), now.strftime("%H%M%S")
        self.dir = project_path(os.path.join("runs", self.date, f"{self.stamp}_{stage}" + (f"_{name}" if name else "")))
        os.makedirs(self.dir, exist_ok=True)
        self.t0 = time.time()
        self._tee = _Tee(os.path.join(self.dir, "log.txt"))
        sys.stdout = sys.stderr = self._tee
        self.manifest = dict(stage=stage, name=name, date=self.date, started_at=now.strftime("%Y-%m-%d %H:%M:%S"),
                             dir=self.dir, status="running", finished_at=None, duration_s=None, metrics={})
        if cfg is not None:
            save_json(cfg, os.path.join(self.dir, "config.json"))
        if args is not None:
            save_json(vars(args) if hasattr(args, "__dict__") else args, os.path.join(self.dir, "args.json"))
        try:
            save_json(collect_env(), os.path.join(self.dir, "env.json"))
        except Exception as e:  # environment snapshot must never block the experiment
            print(f"[run] env snapshot failed: {e}")
        print(f"[run] {stage} run dir: {self.dir}")

    def path(self, *parts):
        p = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def save(self, obj, filename):
        return save_json(obj, os.path.join(self.dir, filename))

    def finish(self, metrics=None, status="ok"):
        self.manifest.update(status=status, finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             duration_s=round(time.time() - self.t0, 1), metrics=metrics or {})
        save_json(self.manifest, os.path.join(self.dir, "run.json"))
        os.makedirs(project_path("runs"), exist_ok=True)
        with open(project_path(f"runs/latest_{self.stage}.txt"), "w", encoding="utf-8") as f:
            f.write(self.dir)
        _update_day_index(self.date)
        sys.stdout, sys.stderr = self._tee.stdout, self._tee.stderr
        self._tee.f.close()
        print(f"[run] finished ({status}) in {self.manifest['duration_s']}s -> {self.dir}")
        return self.dir
