"""Process-wide Python startup defaults for this project."""
import os

# Avoid Hugging Face Hub's Xet backend on this machine. Downloads for large
# model files can hang with hf_xet, while regular HTTP downloads are reliable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
