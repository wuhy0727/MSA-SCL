"""MSA-SCL: Self-Correction Learning for Multimodal Sentiment Analysis on CMU-MOSI.

Implementation follows the feasibility report (Phase 0 classical baseline + Phase 1 LLaVA-1.5-7B NF4 QLoRA + DPO).
Environment: conda env `SCL` (python 3.10, torch 2.8.0+cu128, transformers 4.51.3, peft 0.21.3, trl 0.19.1,
bitsandbytes 0.50.2). Hardware: RTX 5080 Laptop 16GB (Blackwell, CUDA 12.8).
"""
