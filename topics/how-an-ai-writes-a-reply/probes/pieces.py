# pieces.py
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-230M", revision="40cb2ad3b3044d5a41eee083a6103c8b523afa45")
q = "What is the capital of France?"
plain = tok(q).input_ids
chat = tok.apply_chat_template([{"role":"user","content":q}], add_generation_prompt=True, tokenize=True)["input_ids"]
for n, ids in (("plain", plain), ("chat", chat)):
    print(n, len(ids), [(tok.convert_ids_to_tokens(i), i) for i in ids])
for s in ["Where Coffee Meets Community", "Where Coffee Meets Community: Your Perfect Spot to Sip and Connect!"]:
    ids = tok(s, add_special_tokens=False).input_ids
    print(len(ids), [(tok.convert_ids_to_tokens(i), i) for i in ids])
