"""Real single-puzzle latency with the actual stop decisions, randomized within each puzzle."""

import csv
import json
import random
import time

import torch

from .infer import batch_for, confidence, decode, load
from .paths import CONFIGS, DATA, RESULTS
from .policy import read, valid


@torch.no_grad()
def run(m, b, q, mode, k):
    torch.mps.synchronize()
    start = time.perf_counter_ns()
    with torch.device("mps"):
        carry = m.initial_carry(b)
    streak = 0
    prev = None
    for t in range(1, 17):
        carry, out = m(carry, b)
        if t == 16:
            break
        if mode == "Learned" and out["q_halt_logits"].item() > 0:
            break
        if mode == "Confidence" and confidence(out["logits"], b["inputs"]).item() >= k:
            break
        if mode in ("Stability", "Rules"):
            p = decode(out["logits"][0].argmax(-1).tolist())
            if mode == "Rules" and valid(q, p):
                break
            if mode == "Stability":
                streak = streak + 1 if p == prev else 1
                if streak >= k:
                    break
                prev = p
    p = decode(out["logits"][0].argmax(-1).tolist())
    torch.mps.synchronize()
    return t, p, (time.perf_counter_ns() - start) / 1e6


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = load()
    params = json.loads((CONFIGS / "thresholds.json").read_text())
    data = read(DATA / "custom.csv")
    rng = random.Random(103)
    ids = [i * 5 + j for i in rng.sample(range(500), 20) for j in range(5)]
    rng.shuffle(ids)
    q = read(DATA / "validation.csv")[0]["question"]
    for mode, k in params.items():
        run(model, batch_for([q]), q, mode, k)
    with (RESULTS / "latency.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "mode", "ms", "steps", "correct", "prediction"])
        for n, i in enumerate(ids, 1):
            q = data[i]["question"]
            b = batch_for([q])
            for mode in rng.sample(list(params), len(params)):
                t, p, ms = run(model, b, q, mode, params[mode])
                w.writerow([i, mode, ms, t, int(p == data[i]["answer"]), p])
            f.flush()
            if n % 10 == 0:
                print(n, "puzzles", flush=True)
