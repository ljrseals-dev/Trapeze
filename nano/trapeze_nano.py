#!/usr/bin/env python3
"""trapeze-nano: a tiny char-level GPT trained from scratch on this repo's own text.
PURPOSE: exercise the full weights pipeline (train -> save -> INT8 quantize -> verify -> hash) on CPU.
It is NOT the Trapeze model, cannot do coding tasks, and mostly memorizes its ~20 KB corpus.

  python nano/trapeze_nano.py train [--steps 1500]
  python nano/trapeze_nano.py quantize
  python nano/trapeze_nano.py sample "### User\\nWrite ...\\n### Trapeze\\n"
"""
import argparse, hashlib, json, math, pathlib, time
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import save_file, load_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "checkpoints"
CFG = dict(n_layer=4, n_head=4, d_model=128, ctx=256)

def corpus():
    parts = [(ROOT / "prompts/trapeze_system.txt").read_text()]
    for l in open(ROOT / "examples/few_shot/secure_few_shot.jsonl"):
        e = json.loads(l); parts.append(f"### User\n{e['user']}\n### Trapeze\n{e['assistant']}\n")
    for f in ["examples/secure_coding_patterns.md", "examples/agent_workflow.md"]:
        parts.append((ROOT / f).read_text())
    return "\n\n".join(parts)

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.ln1 = nn.LayerNorm(d); s.ln2 = nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d)
        s.fc1 = nn.Linear(d, 4 * d); s.fc2 = nn.Linear(4 * d, d)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + s.proj(a)
        return x + s.fc2(F.gelu(s.fc1(s.ln2(x))))

class GPT(nn.Module):
    def __init__(s, vocab, n_layer, n_head, d_model, ctx):
        super().__init__(); s.ctx = ctx
        s.tok = nn.Embedding(vocab, d_model); s.pos = nn.Embedding(ctx, d_model)
        s.blocks = nn.ModuleList(Block(d_model, n_head) for _ in range(n_layer))
        s.ln = nn.LayerNorm(d_model); s.head = nn.Linear(d_model, vocab, bias=False)
    def forward(s, idx, targets=None):
        T = idx.shape[1]; x = s.tok(idx) + s.pos(torch.arange(T))
        for b in s.blocks: x = b(x)
        logits = s.head(s.ln(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def batch(data, bs, ctx):
    ix = torch.randint(len(data) - ctx - 1, (bs,))
    return torch.stack([data[i:i + ctx] for i in ix]), torch.stack([data[i + 1:i + ctx + 1] for i in ix])

@torch.no_grad()
def eval_loss(m, data, n=20):
    m.eval(); ls = [m(*batch(data, 16, m.ctx))[1].item() for _ in range(n)]; m.train(); return sum(ls) / n

def load_model():
    meta = json.load(open(OUT / "trapeze-nano.json"))
    m = GPT(len(meta["chars"]), **meta["cfg"]); m.load_state_dict(load_file(OUT / "trapeze-nano.safetensors")); m.eval()
    return m, meta

def train(steps):
    torch.manual_seed(0); torch.set_num_threads(2)
    text = corpus(); chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text]); cut = int(0.9 * len(data)); tr, va = data[:cut], data[cut:]
    m = GPT(len(chars), **CFG); n = sum(p.numel() for p in m.parameters())
    print(f"corpus {len(text)} chars, vocab {len(chars)}, params {n:,}")
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01); t0 = time.time()
    for s in range(1, steps + 1):
        lr = 3e-3 * 0.5 * (1 + math.cos(math.pi * s / steps))
        for g in opt.param_groups: g["lr"] = lr
        _, loss = m(*batch(tr, 32, CFG["ctx"])); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if s % 25 == 0 or s == 1: print(f"step {s:5d} train {loss.item():.3f} val {eval_loss(m, va):.3f}  {time.time()-t0:.0f}s")
    OUT.mkdir(exist_ok=True)
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    save_file(sd, OUT / "trapeze-nano.safetensors")
    json.dump({"cfg": CFG, "chars": chars, "params": n, "steps": steps, "train_loss": eval_loss(m, tr), "val_loss": eval_loss(m, va),
               "note": "Toy char-level model trained on repo text; NOT Trapeze."}, open(OUT / "trapeze-nano.json", "w"))
    print("saved", OUT / "trapeze-nano.safetensors")

def quantize():
    m, meta = load_model(); chars = meta["chars"]; stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in corpus() if c in stoi]); torch.manual_seed(1)
    torch.manual_seed(1); base = eval_loss(m, data, 50); q, deq, fp32_b, q_b = {}, {}, 0, 0
    for k, w in m.state_dict().items():
        fp32_b += w.numel() * 4
        if w.ndim == 2 and "tok" not in k and "pos" not in k:       # Linear weights -> per-output-channel INT8
            s = (w.abs().amax(dim=1, keepdim=True) / 127).clamp_min(1e-9)
            qi = torch.clamp(torch.round(w / s), -127, 127).to(torch.int8)
            q[k + ".int8"] = qi; q[k + ".scale"] = s.squeeze(1).float(); deq[k] = qi.float() * s; q_b += qi.numel() + s.numel() * 4
        else:
            q[k] = w.clone(); deq[k] = w; q_b += w.numel() * 4
    save_file({k: v.contiguous() for k, v in q.items()}, OUT / "trapeze-nano-int8.safetensors")
    m.load_state_dict(deq); torch.manual_seed(1); ql = eval_loss(m, data, 50)  # same batches as the FP32 eval
    r = {"fp32_loss": base, "int8_loss": ql, "loss_delta": ql - base, "fp32_bytes": fp32_b, "int8_bytes": q_b, "ratio": fp32_b / q_b}
    json.dump(r, open(OUT / "quantization_report.json", "w"), indent=2); print(json.dumps(r, indent=2))

def sample(prompt, n=400, temp=0.7):
    m, meta = load_model(); stoi = {c: i for i, c in enumerate(meta["chars"])}
    idx = torch.tensor([[stoi[c] for c in prompt if c in stoi]]); torch.manual_seed(0)
    for _ in range(n):
        p = F.softmax(m(idx[:, -m.ctx:])[0][:, -1] / temp, -1); idx = torch.cat([idx, torch.multinomial(p, 1)], 1)
    print("".join(meta["chars"][i] for i in idx[0].tolist()))

def manifest():
    files = sorted(OUT.glob("trapeze-nano*")) + [OUT / "quantization_report.json"]
    man = {"model": "trapeze-nano", "warning": "Toy char-level model. Not Trapeze. Memorizes its small corpus.",
           "files": {f.name: {"sha256": sha(f), "bytes": f.stat().st_size} for f in files if f.exists()}}
    json.dump(man, open(OUT / "MANIFEST.json", "w"), indent=2); print("manifest written")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "quantize", "sample", "manifest"])
    ap.add_argument("arg", nargs="?", default="### User\nWrite a Python function that looks up a user by username in SQLite.\n### Trapeze\n")
    ap.add_argument("--steps", type=int, default=1500); a = ap.parse_args()
    {"train": lambda: train(a.steps), "quantize": quantize, "sample": lambda: sample(a.arg.encode().decode("unicode_escape")), "manifest": manifest}[a.cmd]()
