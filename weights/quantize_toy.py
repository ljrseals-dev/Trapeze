#!/usr/bin/env python3
"""Per-output-channel symmetric INT8 quantization of the toy MLP, with error report.
This demonstrates the method on a toy; it does NOT quantize a real LLM (see quantization/README.md).
Usage: quantize_toy.py ../examples/weights/tiny_mlp_example_weights.json [-o out.json]
"""
import argparse, json
import numpy as np

def quant(w):
    w = np.asarray(w, dtype=np.float32)
    w2 = w if w.ndim == 2 else w[None, :]
    scale = np.maximum(np.abs(w2).max(axis=1, keepdims=True) / 127.0, 1e-12)
    q = np.clip(np.round(w2 / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32), w2

def forward(p, x):
    h = np.maximum(p["layer1.weight"] @ x + p["layer1.bias"], 0)
    return p["layer2.weight"] @ h + p["layer2.bias"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("-o", "--out")
    a = ap.parse_args()
    doc = json.load(open(a.file)); W = {k: np.array(v, dtype=np.float32) for k, v in doc["weights"].items()}
    out, deq = {}, dict(W)
    for k, w in W.items():
        if k.endswith(".weight"):
            q, s, w2 = quant(w); out[k] = {"int8": q.tolist(), "scale": s.ravel().tolist()}
            deq[k] = (q.astype(np.float32) * s).reshape(w.shape)
            print(f"{k}: max abs err {np.abs(deq[k]-w).max():.5f}")
        else:
            out[k] = {"fp32": w.tolist()}
    rng = np.random.default_rng(0); errs = []
    for _ in range(1000):
        x = rng.normal(size=4).astype(np.float32)
        errs.append(np.abs(forward(W, x) - forward(deq, x)).max())
    print(f"output max abs err over 1000 random inputs: max={max(errs):.5f} mean={np.mean(errs):.5f}")
    if a.out:
        json.dump({"model_name": doc.get("model_name", "tiny_mlp"), "dtype": "int8+fp32-bias", "weights": out}, open(a.out, "w"))
        print("wrote", a.out)

if __name__ == "__main__":
    main()
