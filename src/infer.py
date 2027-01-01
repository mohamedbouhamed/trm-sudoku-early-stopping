"""Record all 16 TRM steps for the generated puzzles or the validation set."""

import argparse
import csv
import json
import sys
import time

import torch

from .paths import CONFIGS, DATA, RESULTS, ROOT
from .policy import read

sys.path.insert(0, str(ROOT / "official-trm"))
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1  # noqa: E402


def load():
    cfg = json.loads((CONFIGS / "model.json").read_text())
    model = TinyRecursiveReasoningModel_ACTV1(cfg)
    state = torch.load(ROOT / "sudoku-att.pt", weights_only=True, map_location="cpu")
    print(
        model.load_state_dict(
            {k.removeprefix("_orig_mod.model."): v for k, v in state.items()},
            strict=True,
        )
    )
    count = sum(p.numel() for p in model.parameters())
    print(
        "Parameters:",
        count,
        "plus puzzle embedding:",
        model.puzzle_emb.weights.numel(),
        flush=True,
    )
    return model.eval().to("mps")


def batch_for(q):
    return dict(
        inputs=torch.tensor(
            [[1 if c == "." else int(c) + 1 for c in x] for x in q],
            dtype=torch.int32,
            device="mps",
        ),
        puzzle_identifiers=torch.zeros(len(q), dtype=torch.int32, device="mps"),
    )


def confidence(logits, inputs):
    x = logits.float()
    s = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    p = s.amax(-1) / s.sum(-1)
    return (p * (inputs == 1)).sum(-1) / (inputs == 1).sum(-1)


def decode(row):
    return "".join("_0123456789"[v] for v in row)


@torch.no_grad()
def trace(model, name):
    data = read(DATA / (name + ".csv"))
    start = time.perf_counter()
    with (RESULTS / (name + "-trace.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "step", "prediction", "confidence", "halt"])
        for i in range(0, len(data), 32):
            q = [r["question"] for r in data[i : i + 32]]
            b = batch_for(q)
            with torch.device("mps"):
                carry = model.initial_carry(b)
            preds = []
            stats = []
            for t in range(16):
                carry, o = model(carry, b)
                preds.append(o["logits"].argmax(-1))
                stats.append(
                    torch.stack(
                        [confidence(o["logits"], b["inputs"]), o["q_halt_logits"]], -1
                    )
                )
            stats = torch.stack(stats).cpu().tolist()
            for t, rows in enumerate(torch.stack(preds).cpu().tolist()):
                for j, row in enumerate(rows):
                    w.writerow([i + j, t + 1, decode(row), *stats[t][j]])
            f.flush()
            print(name, i + len(q), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", choices=["validation", "custom"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = load()
    for name in args.samples:
        trace(model, name)
