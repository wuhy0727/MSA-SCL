# Data directory

Raw data are **not** redistributed in this repository. Put the MMSA-format feature files here:

```text
data/
  mosi.pkl
  mosei.pkl
  frames/          # optional LLaVA key-frame images
  frames_mosei/    # optional MOSEI key-frame images
  raw_mosei/       # optional raw videos for frame extraction
```

The default configs use `data/mosi.pkl` and `data/mosei.pkl`. The pickles are the
standard MMSA speaker-independent splits (`train/valid/test`). The code expects:

- MOSI: 1,284 / 229 / 686 utterances; text 768-d BERT, audio 5-d, vision 20-d.
- MOSEI: 16,326 / 1,871 / 4,659 utterances; text 768-d BERT, audio 74-d, vision 35-d.
- aligned-50 features (`text`: 50x768, `audio`: 50x5 or 50x74, `vision`: 50x20 or 50x35).

The pickles used by the code contain these split keys:

```text
raw_text
text
audio
vision
text_bert
annotations
classification_labels
regression_labels
id   # "<video_id>$_$<clip_id>"
```

`src/data.py` documents the exact field usage and label mapping. The original
CMU-MOSI / CMU-MOSEI data and the MMSA toolkit are the authoritative sources;
follow their licenses and terms of use. The LLaVA branches in the main paper use
the text prompt only (the optional `--use_frames` flag requires the frame
directories above, but it is not part of the reported main results).

To obtain the pickles, use the MMSA data preparation pipeline (MMSA v2.2.1 was
used in the paper) or request the preprocessed aligned-50 features from the
dataset providers. Keep the file names and split keys as above unless you update
the configs and `load_mosi()` accordingly.
