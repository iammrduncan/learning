# wrongsize.py
import textwrap
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from load import REPO, REV

cfg = AutoConfig.from_pretrained(REPO, revision=REV)
print("intermediate_size in config:", cfg.intermediate_size)
cfg.intermediate_size = 3072          # edit one setting
try:
    AutoModelForCausalLM.from_pretrained(
        REPO, revision=REV, config=cfg, dtype=torch.bfloat16)
    print("loaded")
except RuntimeError as e:
    print(textwrap.fill("RuntimeError: " + str(e), 60))
