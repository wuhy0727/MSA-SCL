"""Extract one key frame (clip midpoint) per MOSEI utterance clip from the downloaded raw videos,
then generate a frames-enabled config for the vision ablation.

Source (user-downloaded):  data/raw_mosei/<video_id>/<clip_id>.mp4
Output:                    data/frames_mosei/<video_id>_<clip_id>.jpg
Generated config:          configs/mosei_binary_neg_frames.json  (frames_dir + use_frames on)

Coverage note: the local Raw directory currently matches 6224/22856 (~27%) of the pkl ids
(partial download); unmatched samples fall back to text-only automatically.

Usage (project root):
    python src/extract_frames_mosei.py                       # default config mosei_binary_neg.json
    python src/extract_frames_mosei.py --config configs/mosei_binary_pos.json

Vision ablation afterwards:
    python test.py --config configs/mosei_binary_neg_frames.json --use_frames --name frames
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def duration_of(ff, path):
    r = subprocess.run([ff, "-i", path], capture_output=True, text=True, errors="replace")
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", r.stderr)
    return (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 0.0


def main():
    import imageio_ffmpeg
    from data import load_mosi
    from utils import Timer, load_config, project_path

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mosei_binary_neg.json")
    ap.add_argument("--raw_dir", default="data/raw_mosei")
    ap.add_argument("--frames_dir", default="data/frames_mosei")
    a = ap.parse_args()
    cfg_path = project_path(a.config)
    cfg = load_config(cfg_path)
    raw_dir = a.raw_dir
    out_dir = project_path(a.frames_dir)
    os.makedirs(out_dir, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    done = missing = failed = skipped = 0
    with Timer("MOSEI frame extraction"):
        for split, recs in splits.items():
            for r in recs:
                dst = os.path.join(out_dir, f"{r['video_id']}_{r['clip_id']}.jpg")
                if os.path.exists(dst):
                    skipped += 1
                    continue
                src = os.path.join(raw_dir, r["video_id"], r["clip_id"] + ".mp4")
                if not os.path.exists(src):
                    missing += 1
                    continue
                mid = max(duration_of(ff, src) / 2.0, 0.0)
                cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{mid:.3f}", "-i", src,
                       "-frames:v", "1", "-q:v", "2", dst]
                if subprocess.run(cmd).returncode == 0 and os.path.exists(dst):
                    done += 1
                else:
                    failed += 1
    total = sum(len(recs) for recs in splits.values())
    print(f"[frames-mosei] extracted={done} skipped={skipped} missing_clip={missing} failed={failed} "
          f"(matched {total - missing}/{total} = {100.0 * (total - missing) / max(total, 1):.1f}%) -> {out_dir}")

    # frames-enabled config next to the source config
    frames_cfg = json.loads(json.dumps(cfg))
    frames_cfg["data"]["frames_dir"] = a.frames_dir if os.path.isabs(a.frames_dir) else "data/frames_mosei"
    frames_cfg.setdefault("inference", {})["use_frames"] = True
    base = os.path.basename(cfg_path)
    out_cfg = os.path.join(ROOT, "configs", base.replace(".json", "") + "_frames.json")
    with open(out_cfg, "w", encoding="utf-8") as f:
        json.dump(frames_cfg, f, ensure_ascii=False, indent=2)
    print(f"[frames-mosei] frames config -> {out_cfg}")
    print(f"[frames-mosei] next: python test.py --config configs/{os.path.basename(out_cfg)} --use_frames --name frames")


if __name__ == "__main__":
    main()
