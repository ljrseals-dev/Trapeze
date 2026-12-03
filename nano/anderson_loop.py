#!/usr/bin/env python3
"""
Anderson-accelerated + damped looped transformer for trapeze-nano.

Implements the fixed-point accelerator used by @atiorh
(Conformer [10-13] · ×4 Anderson) on the tiny 4-layer char-level GPT
so you can see the effect immediately on CPU.

Also includes the simpler damped half-step (Burtenshaw-style) for comparison.

Usage:
  python nano/anderson_loop.py                       # compare normal / damped / Anderson
  python nano/anderson_loop.py --loops 3 --m 2 --beta 0.7
  python nano/anderson_loop.py --sample "### User\\nWrite a safe SQLite lookup\\n### Trapeze\\n"
"""
from __future__ import annotations
import argparse
import pathlib
import sys
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nano.trapeze_nano import GPT, load_model, CFG, OUT  # noqa: E402


# ---------------------------------------------------------------------------
# Anderson acceleration (classic form used in Deep Equilibrium / fixed-point literature)
# ---------------------------------------------------------------------------

class AndersonAccelerator:
    """
    Maintains a short history of residuals and mixes them to accelerate
    fixed-point iteration of a residual map F(x) = g(x) - x.

    Matches the form in Chen et al. Table 1 (Anderson (m, β)).
    """
    def __init__(self, m: int = 3, beta: float = 1.0):
        self.m = max(1, m)
        self.beta = beta
        self.X: list[torch.Tensor] = []   # past states
        self.F: list[torch.Tensor] = []   # past residuals F(x) = g(x) - x

    def reset(self):
        self.X.clear()
        self.F.clear()

    @torch.no_grad()
    def step(self, x: torch.Tensor, g_of_x: torch.Tensor) -> torch.Tensor:
        """
        One Anderson step.
        x      : current residual-stream state
        g_of_x : result of applying the (looped) block to x
        returns: accelerated next state
        """
        f = g_of_x - x                         # residual

        self.X.append(x.detach().clone())
        self.F.append(f.detach().clone())
        if len(self.X) > self.m + 1:
            self.X.pop(0)
            self.F.pop(0)

        n = len(self.F)
        if n < 2:
            # not enough history → plain damped residual step
            return x + self.beta * f

        # Build ΔF and ΔX from the last n residuals / states
        # We solve min_γ || f_n - ΔF γ ||  (least-squares)
        Fmat = torch.stack([self.F[i] - self.F[-1] for i in range(n - 1)], dim=-1)
        orig_shape = f.shape
        f_flat = f.reshape(-1)
        F_flat = Fmat.reshape(-1, n - 1)

        try:
            sol = torch.linalg.lstsq(F_flat, f_flat.unsqueeze(1), driver="gelsd")
            gamma = sol.solution.squeeze(1)
        except Exception:
            return x + self.beta * f

        Xmat = torch.stack([self.X[i] - self.X[-1] for i in range(n - 1)], dim=-1)
        X_flat = Xmat.reshape(-1, n - 1)

        x_extrap = (self.X[-1].reshape(-1) - X_flat @ gamma).reshape(orig_shape)
        f_extrap = (self.F[-1].reshape(-1) - F_flat @ gamma).reshape(orig_shape)

        return (1.0 - self.beta) * x_extrap + self.beta * (x_extrap + f_extrap)


# ---------------------------------------------------------------------------
# Looped forwards
# ---------------------------------------------------------------------------

@torch.no_grad()
def damped_looped_forward(
    model: GPT,
    idx: torch.Tensor,
    loop_start: int = 1,
    loop_end: int = 2,
    num_loops: int = 2,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Simple damped residual looping (Burtenshaw / half-step style).
    Safer on tiny / heavily-memorized models than full Anderson.
    x ← x + α · (g(x) - x)   repeated num_loops times.
    """
    T = idx.shape[1]
    x = model.tok(idx) + model.pos(torch.arange(T, device=idx.device))

    for i in range(0, loop_start):
        x = model.blocks[i](x)

    def apply_window(h: torch.Tensor) -> torch.Tensor:
        for i in range(loop_start, loop_end + 1):
            h = model.blocks[i](h)
        return h

    for _ in range(num_loops):
        g = apply_window(x)
        x = x + alpha * (g - x)

    for i in range(loop_end + 1, len(model.blocks)):
        x = model.blocks[i](x)

    return model.head(model.ln(x))


@torch.no_grad()
def anderson_looped_forward(
    model: GPT,
    idx: torch.Tensor,
    loop_start: int = 1,
    loop_end: int = 2,
    num_loops: int = 4,
    anderson_m: int = 3,
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Forward pass that Anderson-accelerates a mid-block of layers.

    For trapeze-nano (4 layers) the natural window is layers [1, 2]
    (0-based), analogous to @atiorh's Conformer [10-13] · ×4 Anderson.
    """
    T = idx.shape[1]
    x = model.tok(idx) + model.pos(torch.arange(T, device=idx.device))

    for i in range(0, loop_start):
        x = model.blocks[i](x)

    def apply_window(h: torch.Tensor) -> torch.Tensor:
        for i in range(loop_start, loop_end + 1):
            h = model.blocks[i](h)
        return h

    acc = AndersonAccelerator(m=anderson_m, beta=beta)
    for _ in range(num_loops):
        g = apply_window(x)
        x = acc.step(x, g)

    for i in range(loop_end + 1, len(model.blocks)):
        x = model.blocks[i](x)

    return model.head(model.ln(x))


@torch.no_grad()
def normal_forward(model: GPT, idx: torch.Tensor) -> torch.Tensor:
    return model(idx)[0]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def eval_nll(model, data, stoi, method="none", **loop_kwargs):
    """Mean negative log-likelihood on random windows (lower is better)."""
    model.eval()
    ctx = model.ctx
    losses = []
    for _ in range(30):
        i = torch.randint(0, len(data) - ctx - 1, (1,)).item()
        x = data[i : i + ctx].unsqueeze(0)
        y = data[i + 1 : i + ctx + 1]
        if method == "anderson":
            logits = anderson_looped_forward(model, x, **loop_kwargs)
        elif method == "damped":
            logits = damped_looped_forward(model, x, **loop_kwargs)
        else:
            logits = normal_forward(model, x)
        loss = F.cross_entropy(logits[0], y)
        losses.append(loss.item())
    return sum(losses) / len(losses)


def sample(
    model,
    prompt: str,
    chars: list[str],
    n: int = 300,
    temp: float = 0.7,
    method: str = "none",
    **loop_kwargs,
):
    stoi = {c: i for i, c in enumerate(chars)}
    itos = chars
    idx = torch.tensor([[stoi[c] for c in prompt if c in stoi]], dtype=torch.long)
    for _ in range(n):
        ctx = idx[:, -model.ctx :]
        if method == "anderson":
            logits = anderson_looped_forward(model, ctx, **loop_kwargs)
        elif method == "damped":
            logits = damped_looped_forward(model, ctx, **loop_kwargs)
        else:
            logits = normal_forward(model, ctx)
        logits = logits[:, -1, :] / temp
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)
        idx = torch.cat([idx, next_id], dim=1)
    return "".join(itos[i] for i in idx[0].tolist())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Training-free looping on trapeze-nano (Anderson + damped)")
    ap.add_argument("--loops", type=int, default=4, help="Iterations inside the loop window")
    ap.add_argument("--m", type=int, default=3, help="Anderson history depth")
    ap.add_argument("--beta", type=float, default=0.8, help="Anderson mixing parameter (try 0.5–1.0)")
    ap.add_argument("--alpha", type=float, default=0.5, help="Damped-Euler step size")
    ap.add_argument("--start", type=int, default=1, help="First layer of loop window (0-based)")
    ap.add_argument("--end", type=int, default=2, help="Last layer of loop window (0-based)")
    ap.add_argument("--sample", type=str, default=None, help="Optional prompt to sample from")
    ap.add_argument("--n", type=int, default=220, help="Tokens to generate when sampling")
    args = ap.parse_args()

    print("Loading trapeze-nano …")
    model, meta = load_model()
    chars = meta["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    from nano.trapeze_nano import corpus
    data = torch.tensor([stoi[c] for c in corpus() if c in stoi])

    print(f"Model: 4 layers × 128-d  ({meta['params']:,} params)")
    print(f"Loop window: layers [{args.start}–{args.end}]")
    print()

    common = dict(loop_start=args.start, loop_end=args.end, num_loops=args.loops)

    nll_base = eval_nll(model, data, stoi, method="none")
    nll_damped = eval_nll(model, data, stoi, method="damped", alpha=args.alpha, **common)
    nll_anderson = eval_nll(
        model, data, stoi, method="anderson",
        anderson_m=args.m, beta=args.beta, **common,
    )

    print(f"Mean NLL  (normal)           : {nll_base:.4f}")
    print(f"Mean NLL  (damped α={args.alpha})   : {nll_damped:.4f}   (Δ {nll_damped - nll_base:+.4f})")
    print(f"Mean NLL  (Anderson m={args.m} β={args.beta}): {nll_anderson:.4f}   (Δ {nll_anderson - nll_base:+.4f})")
    print()
    print("Note: trapeze-nano is a heavily memorized 848k toy. Aggressive acceleration")
    print("often increases NLL here; on real models (Parakeet / Whisper / Qwen) Anderson")
    print("was the method @atiorh used successfully.")
    print()

    prompt = args.sample or "### User\nWrite a Python function that looks up a user by username in SQLite.\n### Trapeze\n"
    prompt = prompt.encode().decode("unicode_escape")

    print("─" * 60)
    print("NORMAL")
    print("─" * 60)
    print(sample(model, prompt, chars, n=args.n, method="none"))
    print()
    print("─" * 60)
    print(f"DAMPED half-step  (α={args.alpha}, ×{args.loops})")
    print("─" * 60)
    print(sample(model, prompt, chars, n=args.n, method="damped", alpha=args.alpha, **common))
    print()
    print("─" * 60)
    print(f"ANDERSON-accelerated  (m={args.m}, β={args.beta}, ×{args.loops})")
    print("─" * 60)
    print(sample(
        model, prompt, chars, n=args.n, method="anderson",
        anderson_m=args.m, beta=args.beta, **common,
    ))


if __name__ == "__main__":
    main()
