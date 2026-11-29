"""Reference fixture for brolm::hf: tests/ref/hf_models.json.

Runs every checkpoint under weights/hf/<name>/ (config.json +
model.safetensors) through Hugging Face transformers in fp32 on the same
synthetic token ids brolm's test feeds, and records per model:

  causal models (an LM head):
    - the top 20 logits of the last prompt position (index, value),
    - the 16-token greedy continuation;
  encoders (no LM head, e.g. BERT):
    - last_hidden_state rows 0 and L-1, and the mean over all rows.

Usage (needs torch + transformers + safetensors; CUDA optional):
    USE_TF=0 python tests/ref/gen_hf_models.py [WEIGHTS_HF_DIR]
WEIGHTS_HF_DIR defaults to weights/hf relative to the brolm checkout.
"""
import json
import os
import sys

os.environ.setdefault("USE_TF", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(os.path.join(HERE, "..", "..", "weights", "hf"))

import torch  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM  # noqa: E402

PROMPT_LEN = 24


def prompt_ids():
    # The same ids tests/test_hf.cpp builds: inside every vocabulary here.
    return [100 + (i * 7919) % 5000 for i in range(PROMPT_LEN)]


def is_causal(cfg):
    archs = getattr(cfg, "architectures", None) or []
    return any("CausalLM" in a or "LMHeadModel" in a for a in archs)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"prompt_len": PROMPT_LEN, "models": {}}
    ids = torch.tensor([prompt_ids()], device=dev)
    for name in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, name)
        if not os.path.isfile(os.path.join(d, "config.json")):
            continue
        cfg = AutoConfig.from_pretrained(d)
        rec = {"model_type": cfg.model_type}
        with torch.no_grad():
            if is_causal(cfg):
                m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).to(dev).eval()
                logits = m(ids).logits[0, -1].float()
                top = torch.topk(logits, 20)
                rec["causal"] = True
                rec["top_idx"] = [int(i) for i in top.indices]
                rec["top_val"] = [float(v) for v in top.values]
                seq = ids
                greedy = []
                for _ in range(16):
                    nxt = int(m(seq).logits[0, -1].argmax())
                    greedy.append(nxt)
                    seq = torch.cat([seq, torch.tensor([[nxt]], device=dev)], dim=1)
                rec["greedy"] = greedy
            else:
                m = AutoModel.from_pretrained(d, dtype=torch.float32).to(dev).eval()
                h = m(ids).last_hidden_state[0].float()
                rec["causal"] = False
                rec["row0"] = [float(x) for x in h[0]]
                rec["row_last"] = [float(x) for x in h[-1]]
                rec["mean"] = [float(x) for x in h.mean(dim=0)]
        out["models"][name] = rec
        print(name, cfg.model_type, "causal" if rec["causal"] else "encoder")
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
    path = os.path.join(HERE, "hf_models.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print("wrote", path)


if __name__ == "__main__":
    main()
