"""Sanity check for the SFT control: tokenizer behaviour and the saved DPO pairs (CPU only, no model)."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from utils import load_config, load_json  # noqa: E402

cfg = load_config(sys.argv[1])
for k in ("hf_home", "hf_endpoint"):
    if cfg["model"].get(k):
        os.environ.setdefault("HF_HOME" if k == "hf_home" else "HF_ENDPOINT", cfg["model"][k])
from transformers import AutoProcessor  # noqa: E402

proc = AutoProcessor.from_pretrained(cfg["model"]["name"])
tok = proc.tokenizer
s = "USER: Statement: hello world ASSISTANT:"
print("bos", tok.bos_token_id, "eos", tok.eos_token_id, "pad", tok.pad_token_id,
      "| default encoding starts with bos:", tok(s)["input_ids"][0] == tok.bos_token_id)
for w in ["Negative", "non-Negative", "Non-Negative", "Positive"]:
    print(repr(w), tok(w, add_special_tokens=False)["input_ids"])
p = load_json(sys.argv[2])
pairs = p["pairs"]
print("pairs", len(pairs), "stats", p["stats"])
print("unique ids", len({x["id"] for x in pairs}), "types", Counter(x["type"] for x in pairs))
print("chosen texts (top)", Counter(x["chosen"][:40] for x in pairs).most_common(6))
print("rejected texts (top)", Counter(x["rejected"][:40] for x in pairs).most_common(6))
print("prompt starts", repr(pairs[0]["prompt"][:70]), "ends", repr(pairs[0]["prompt"][-40:]))
lens = sorted(len(tok(x["prompt"] + x["chosen"], add_special_tokens=False)["input_ids"]) for x in pairs)
print("token length max", lens[-1], "p99", lens[int(0.99 * len(lens))])
