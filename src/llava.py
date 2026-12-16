"""LLaVA-1.5-7B (NF4 QLoRA) wrapper: loading, prompt construction, batched generation and
class confidence from teacher-forced full label verbalizers (see data.label_verbalizers)."""
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import frame_path
from utils import project_path

INSTR = "Answer with one word (Positive, Negative or Neutral) first, then briefly explain the evidence."


def build_prompt(record, mode="answer", prev=None, image=False, label_names=None):
    text = record["text"]
    instr = (f"Answer with one word ({', '.join(label_names)}) first, then briefly explain the evidence."
             if label_names else INSTR)
    if mode == "answer":
        user = f"Statement: {text}\nWhat is the sentiment expressed by the speaker in this statement? {instr}"
    elif mode == "revise":
        user = (f"Statement: {text}\nYour initial answer: {prev}\n"
                f"Re-examine the statement. Keep your initial answer if it is correct; change it only if you find a clear reason. "
                f"Give your final answer. Start with one word ({', '.join(label_names) if label_names else 'Positive, Negative or Neutral'}), then briefly explain the evidence.")
    elif mode == "q_plus_i":  # used for DPO pairs in Q+I mode
        user = (f"Statement: {text}\nInitial answer: {prev}\n"
                f"Based on the statement and the initial answer, give your final answer. {instr}")
    else:
        raise ValueError(mode)
    return "USER: " + ("<image>\n" if image else "") + user + " ASSISTANT:"


def build_prompt_for(record, cfg, mode="answer", prev=None, image=False):
    """build_prompt with label names taken from the config (supports binary settings).
    The default 3-class setting keeps the exact original hardcoded prompt (byte-identical)."""
    names = list(cfg["data"].get("label_names") or [])
    if not names or set(names) == {"Positive", "Negative", "Neutral"}:
        return build_prompt(record, mode, prev, image)  # original 3-class wording, unchanged
    return build_prompt(record, mode, prev, image, label_names=names)


def load_llava(cfg, adapter_dir=None, for_training=False):
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

    m = cfg["model"]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=m["quant_type"],
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True) \
        if m["load_in_4bit"] else None
    dtype = torch.bfloat16 if m["torch_dtype"] == "bfloat16" else torch.float16
    model = LlavaForConditionalGeneration.from_pretrained(
        m["name"], quantization_config=quant, torch_dtype=dtype, device_map=m["device_map"], low_cpu_mem_usage=True)
    proc = AutoProcessor.from_pretrained(m["name"])
    proc.tokenizer.padding_side = "left"
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, project_path(adapter_dir))
        model.eval()
    elif for_training and cfg["lora"].get("enabled", True):
        from peft import LoraConfig, get_peft_model
        l = cfg["lora"]
        lcfg = LoraConfig(r=l["r"], lora_alpha=l["lora_alpha"], lora_dropout=l["lora_dropout"],
                          target_modules=l["target_modules"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        model.print_trainable_parameters()
    if for_training:
        model.config.use_cache = False
        model.enable_input_require_grads()
    return model, proc


def _label_token_ids(proc, names):
    tok, ids = proc.tokenizer, []
    for n in names:
        cands = set()
        for s in (n, " " + n, n.lower(), " " + n.lower()):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                cands.add(enc[0])
        ids.append(sorted(cands))
    return ids


def parse_label(text, names):
    m = re.search(r"\b(" + "|".join(names) + r")\b", text, flags=re.IGNORECASE)
    return None if m is None else [n.lower() for n in names].index(m.group(1).lower())


def parse_label_binary(text, names, aliases):
    """Binary settings: the model may answer with 3-class words; map them semantically.
    E.g. under neg-vs-nonneg, "Positive"/"Neutral"/"Non-Negative" -> non-Negative (1)."""
    vocab = sorted({n.lower() for n in names} | set(aliases), key=len, reverse=True)
    m = re.search(r"\b(" + "|".join(vocab) + r")\b", text, flags=re.IGNORECASE)
    if m is None:
        return None
    w = m.group(1).lower()
    if w in {n.lower() for n in names}:
        return [n.lower() for n in names].index(w)
    return aliases[w]


@torch.no_grad()
def generate_batch(model, proc, prompts, images, max_new_tokens, layout="standard"):
    inputs = encode_prompts(proc, prompts, images, layout).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    seqs = out.sequences[:, inputs["input_ids"].shape[1]:]
    texts = proc.tokenizer.batch_decode(seqs, skip_special_tokens=True)
    return texts, out.scores[0].float()


def _pad_left(tok, rows, max_len=None):
    """Left-pad a list of 1-D token id tensors with the tokenizer pad token."""
    width = max_len or max(len(r) for r in rows)
    ids = torch.full((len(rows), width), tok.pad_token_id, dtype=rows[0].dtype)
    am = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        n = len(r)
        ids[i, width - n:] = r
        am[i, width - n:] = 1
    return ids, am


def encode_prompts(proc, prompts, images=None, layout="standard"):
    """Tokenize prompts in a chosen layout.

    Layouts:
      standard   : processor default ([BOS] prompt) -- ordinary inference
      no_bos     : [prompt] (TRL 0.19 DPO actually trained without BOS)
      no_bos_eos : [prompt] [EOS] (the old 'dpo' demo layout without BOS)
      bos_eos    : [BOS] prompt [EOS] (the old demo/eval_layout 'dpo' layout)
    """
    if layout not in ("standard", "no_bos", "no_bos_eos", "bos_eos"):
        raise ValueError(layout)
    kwargs = dict(text=prompts, return_tensors="pt", padding=True)
    if images:
        kwargs["images"] = images
    enc = proc(**kwargs)
    if layout == "standard":
        return enc
    tok = proc.tokenizer
    ids, am = enc["input_ids"], enc["attention_mask"]
    rows = []
    for i in range(ids.shape[0]):
        keep = ids[i][am[i].bool()]
        if layout in ("no_bos", "no_bos_eos") and keep.numel() and tok.bos_token_id is not None \
                and int(keep[0]) == int(tok.bos_token_id):
            keep = keep[1:]
        if layout in ("no_bos_eos", "bos_eos") and tok.eos_token_id is not None:
            keep = torch.cat([keep, torch.tensor([tok.eos_token_id], dtype=keep.dtype, device=keep.device)])
        rows.append(keep)
    new_ids, new_am = _pad_left(tok, rows)
    enc["input_ids"], enc["attention_mask"] = new_ids, new_am
    return enc


def score_labels(first_logits, label_ids):
    """DEPRECATED first-token scoring (kept only for old exploratory scripts).

    Multi-token labels make this score invalid: 'Negative' starts with '▁Neg' while
    'non-Negative' starts with '▁non', so the restricted first-token softmax collapses to the
    single-word class and its 'confidence' is not a label probability. Use score_label_sequences."""
    rows = []
    for i in range(first_logits.shape[0]):
        vals = [torch.logsumexp(first_logits[i, torch.as_tensor(ids, device=first_logits.device)], 0) for ids in label_ids]
        p = torch.softmax(torch.stack(vals), 0).cpu().numpy()
        rows.append((int(p.argmax()), float(p.max()), [float(x) for x in p]))
    return rows


def label_surface_forms(cfg):
    """All verbalizer surface forms for each class (config name, case variants, binary aliases)."""
    names = cfg["data"]["label_names"]
    verbalizers = cfg["data"].get("label_verbalizers")
    if verbalizers:
        if len(verbalizers) != len(names) or any(not v for v in verbalizers):
            raise ValueError("data.label_verbalizers must have one non-empty list per class")
        return {c: list(v) for c, v in enumerate(verbalizers)}
    forms = {c: set() for c in range(len(names))}

    def add(c, s):
        if isinstance(s, str) and s:
            forms[c].add(s)

    for c, n in enumerate(names):
        add(c, n)
        add(c, n.lower())
        add(c, n[:1].upper() + n[1:])
    task = cfg["data"].get("binary_task")
    if task:
        from data import BINARY_TASKS
        aliases = BINARY_TASKS[task][2]
        for a, c in aliases.items():
            add(c, a)
            add(c, a.lower())
            add(c, a[:1].upper() + a[1:])
    return {c: sorted(v) for c, v in forms.items()}


def _score_surface_forms(model, proc, prompts, forms, images=None, layout="standard"):
    """Total / per-token log-probability of every surface form after each prompt (teacher forcing)."""
    tok = proc.tokenizer
    enc = encode_prompts(proc, prompts, images, layout)
    device = model.device
    base_ids = enc["input_ids"].to(device)
    base_am = enc["attention_mask"].to(device)
    extra = {k: enc[k].to(device) for k in ("pixel_values", "image_sizes") if k in enc}
    N = base_ids.shape[0]
    sums, means, lengths = [], [], []
    for name in forms:
        ls = tok(name, add_special_tokens=False)["input_ids"]
        n = len(ls)
        lt = torch.tensor(ls, dtype=torch.long, device=device).unsqueeze(0).repeat(N, 1)
        ids = torch.cat([base_ids, lt], dim=1)
        am = torch.cat([base_am, torch.ones((N, n), dtype=torch.long, device=device)], dim=1)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=am, **extra)
        logits = out.logits.float()
        lp = F.log_softmax(logits[:, -n - 1:-1], dim=-1)  # positions predicting the n label tokens
        s = lp.gather(2, lt.unsqueeze(-1)).squeeze(-1).sum(1)
        sums.append(s.cpu().numpy())
        means.append((s / n).cpu().numpy())
        lengths.append(n)
    return dict(sum=np.stack(sums, 1), mean=np.stack(means, 1), length=np.asarray(lengths))


def score_label_sequences(model, proc, prompts, label_names, images=None, layout="standard"):
    """Backward-compatible helper: one surface form per class."""
    return _score_surface_forms(model, proc, prompts, label_names, images=images, layout=layout)


def score_label_classes(model, proc, prompts, class_forms, images=None, layout="standard"):
    """Class log-probabilities = logsumexp over all surface forms of that class.

    Binary tasks have many correct verbalizations ('Positive', 'Neutral', 'Non-Negative', ...).
    Scoring only the config label string gives the wrong class posterior (the P0 diagnostic
    measured 229/229 Negative on valid when only 'non-Negative' was scored). Summing over the
    semantically correct surface forms fixes that; the prompt and the prediction rule stay unchanged.
    """
    flat, which = [], []
    for c in sorted(class_forms):
        for f in class_forms[c]:
            flat.append(f)
            which.append(c)
    per = _score_surface_forms(model, proc, prompts, flat, images=images, layout=layout)
    C = len(class_forms)
    cls = []
    for c in range(C):
        idx = [j for j, cc in enumerate(which) if cc == c]
        cls.append(np.logaddexp.reduce(per["sum"][:, idx], axis=1))
    return np.stack(cls, 1)


def predict_records(model, proc, records, cfg, mode="answer", prev_texts=None, use_frames=None, sink=None):
    """Run LLaVA on records. Returns list of dicts: label, label_name, conf, probs, text.

    Progress is printed roughly every inference.log_every_sec seconds (60 by default) with the number of
    done samples, speed and remaining time, so that long splits (MOSEI train: about 2 hours) are not silent.
    sink: optional callable(list_of_(index, result)); receives every finished batch, used to save
    partial results so that an interrupted run can resume."""
    import time
    from utils import log
    model.eval()
    icfg = cfg["inference"]
    names = cfg["data"]["label_names"]
    binary_task = cfg["data"].get("binary_task")
    aliases = {}
    if binary_task:
        from data import BINARY_TASKS
        aliases = BINARY_TASKS[binary_task][2]
    use_frames = icfg.get("use_frames", False) if use_frames is None else use_frames
    class_forms = label_surface_forms(cfg)
    layout = icfg.get("layout", "standard")
    bs, results = icfg["batch_size"], [None] * len(records)
    log_every = float(icfg.get("log_every_sec", 60))
    t0, t_last, done = time.time(), time.time(), 0
    # group by image availability to keep batches homogeneous
    groups = {}
    for i, r in enumerate(records):
        fp = frame_path(r, cfg["data"]["frames_dir"]) if use_frames else None
        groups.setdefault(bool(fp), []).append((i, r, fp))
    for has_img, items in groups.items():
        for s in range(0, len(items), bs):
            chunk = items[s:s + bs]
            imgs = [Image.open(fp).convert("RGB") for _, _, fp in chunk if fp] or None
            prompts = [build_prompt_for(r, cfg, mode, prev_texts[i] if prev_texts else None, bool(fp))
                       for i, r, fp in chunk]
            texts, first = generate_batch(model, proc, prompts, imgs, icfg["max_new_tokens"], layout=layout)
            logits = score_label_classes(model, proc, prompts, class_forms, images=imgs, layout=layout)
            logits = logits - logits.max(1, keepdims=True)
            p = np.exp(logits)
            p = p / p.sum(1, keepdims=True)
            token_arg = p.argmax(1)
            for j, ((i, r, fp), t) in enumerate(zip(chunk, texts)):
                li = int(token_arg[j])
                probs = p[j].tolist()
                if binary_task:
                    lab = parse_label_binary(t, names, aliases)
                else:
                    lab = parse_label(t, names)
                src = "text" if lab is not None else "token"
                lab = li if lab is None else lab
                # confidence is the full-sequence probability of the label actually output
                cf = float(probs[lab])
                results[i] = dict(label=lab, label_name=names[lab], conf=cf, probs=probs,
                                  label_by_token=li, label_source=src, label_score="class_logprob",
                                  text=t.strip(), image=bool(fp))
            if s == 0:
                log(f"[llava] mode={mode} batch={len(chunk)} score=class_logprob "
                    f"sample output: {texts[0][:120]!r} -> probs={p[0].round(4).tolist()} label={results[chunk[0][0]]['label']}")
            done += len(chunk)
            if sink:
                sink([(i, results[i]) for i, _, _ in chunk])
            now = time.time()
            if done == len(records) or now - t_last >= log_every:
                el, per = now - t0, (now - t0) / done
                log(f"[llava] mode={mode} {done}/{len(records)} ({100.0 * done / max(len(records), 1):.1f}%) "
                    f"{per:.2f}s/sample elapsed {el / 60:.1f}min remaining {(len(records) - done) * per / 60:.1f}min")
                t_last = now
    return results


def free_llava(model):
    del model
    torch.cuda.empty_cache()
