"""Extract one key frame (clip midpoint) per MOSI utterance clip for LLaVA's visual input.

Source: data/raw/CMU_MOSI_Raw.zip (hf-mirror tamb2203579/CMU-MOSI), which contains already segmented
per-utterance clips  Raw/<video_id>/<clip_id>.mp4  matching the pkl id "<video_id>$_$<clip_id>".
Output: data/frames/<video_id>_<clip_id>.jpg  (consumed by run_inference.py --use_frames).
"""
import os
import re
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def duration_of(ff, path):
    r = subprocess.run([ff, "-i", path], capture_output=True, text=True, errors="replace")
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", r.stderr)
    return (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 0.0


def main():
    import imageio_ffmpeg
    from data import load_mosi
    from utils import Timer, load_config, project_path

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cfg = load_config()
    splits = load_mosi(cfg["data"]["mosi_pkl"])
    out_dir = project_path(cfg["data"]["frames_dir"])
    os.makedirs(out_dir, exist_ok=True)
    z = zipfile.ZipFile(project_path("data/raw/CMU_MOSI_Raw.zip"))
    names = set(z.namelist())
    done = missing = failed = skipped = 0
    with Timer("frame extraction"), tempfile.TemporaryDirectory() as tmp:
        for split, recs in splits.items():
            for r in recs:
                dst = os.path.join(out_dir, f"{r['video_id']}_{r['clip_id']}.jpg")
                if os.path.exists(dst):
                    skipped += 1
                    continue
                name = f"Raw/{r['video_id']}/{r['clip_id']}.mp4"
                if name not in names:
                    missing += 1
                    continue
                z.extract(name, tmp)
                src = os.path.join(tmp, name)
                mid = max(duration_of(ff, src) / 2.0, 0.0)
                cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{mid:.3f}", "-i", src, "-frames:v", "1", "-q:v", "2", dst]
                if subprocess.run(cmd).returncode == 0 and os.path.exists(dst):
                    done += 1
                else:
                    failed += 1
    print(f"[frames] extracted={done} skipped={skipped} missing_clip={missing} failed={failed} -> {out_dir}")
    if missing:
        print("[frames] WARNING: some pkl ids have no clip in Raw.zip; those samples fall back to text-only")


if __name__ == "__main__":
    main()
