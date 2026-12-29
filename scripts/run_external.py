"""Record all 16 predictions for Sudoku Exchange or Sudoku-Extreme."""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch

from src.paths import CONFIGS, ROOT, RUNS
from src.policy import read

sys.path.insert(0, str(ROOT / "official-trm"))
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1  # noqa: E402


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("sample", choices=["exchange", "extreme"])
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    print(torch.__version__, args, flush=True)
    RUNS.mkdir(exist_ok=True)
    exchange = args.sample == "exchange"
    test_file = RUNS / "exchange.csv" if exchange else ROOT / "test250k.csv"
    prefix = "exchange" if exchange else "trm1000"
    tests = read(test_file)
    if not exchange and len(tests) != 250000:
        raise ValueError("Expected the first 250,000 test records")
    ids = random.Random(42).sample(range(len(tests)), args.size)
    cfg = json.loads((CONFIGS / "model.json").read_text())
    cfg.update(batch_size=args.batch, forward_dtype=args.dtype)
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
    model.eval().to(args.device)
    meta = dict(
        config=cfg,
        torch=torch.__version__,
        parameters=count,
        device=args.device,
        seed=42,
        checkpoint=digest(ROOT / "sudoku-att.pt"),
        test_sha256=digest(test_file),
        test_size=len(tests),
        sample=args.size,
    )
    with (RUNS / (prefix + ".json")).open("w") as file:
        json.dump(meta, file, indent=2)
    start = time.perf_counter()
    with (RUNS / (prefix + "-predictions.csv")).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "step", "question", "answer", "prediction"])
        for i in range(0, len(ids), args.batch):
            idx = ids[i : i + args.batch]
            q = [tests[j]["question"] for j in idx]
            assert all(len(x) == 81 for x in q)
            batch = {
                "inputs": torch.tensor(
                    [[int(d) + 1 if d != "." else 1 for d in x] for x in q],
                    device=args.device,
                    dtype=torch.int32,
                ),
                "puzzle_identifiers": torch.zeros(
                    len(q), device=args.device, dtype=torch.int32
                ),
            }
            with torch.device(args.device):
                carry = model.initial_carry(batch)
            preds = []
            for step in range(16):
                carry, out = model(carry, batch)
                preds.append(out["logits"].argmax(-1))
            assert torch.isfinite(out["logits"]).all().item()
            for step, rows in enumerate(torch.stack(preds).cpu().tolist(), 1):
                for j, row in zip(idx, rows):
                    writer.writerow(
                        [
                            j,
                            step,
                            tests[j]["question"],
                            tests[j]["answer"],
                            "".join("_0123456789"[v] for v in row),
                        ]
                    )
            file.flush()
            print(
                i + len(idx),
                "puzzles in",
                round(time.perf_counter() - start, 2),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    main()
