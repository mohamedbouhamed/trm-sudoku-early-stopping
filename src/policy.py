"""Validate grids and replay the five stopping policies."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from .paths import CONFIGS, DATA, RESULTS


def read(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (RESULTS / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


digits = set("123456789")
units = [range(i, i + 9) for i in range(0, 81, 9)] + [range(i, 81, 9) for i in range(9)]
units += [
    [i + j + k for j in (0, 9, 18) for k in range(3)]
    for i in (0, 3, 6, 27, 30, 33, 54, 57, 60)
]


def valid(q, p):
    if len(q) != 81 or len(p) != 81:
        return False
    return all(x == "." or x == y for x, y in zip(q, p)) and all(
        {p[j] for j in u} == digits for u in units
    )


def traces(name):
    data = read(DATA / (name + ".csv"))
    runs = [[] for _ in data]
    for r in read(RESULTS / (name + "-trace.csv")):
        run = runs[int(r["id"])]
        assert int(r["step"]) == len(run) + 1
        c, h = float(r["confidence"]), float(r["halt"])
        assert 0 <= c <= 1 and math.isfinite(h) and len(r["prediction"]) == 81
        run.append((r["prediction"], c, h))
    assert all(len(r) == 16 for r in runs)
    return list(zip(data, runs))


def decide(q, run, mode, k):
    """Return the first qualifying (step, grid), falling back to step 16."""
    streak = 0
    prev = None
    for t, (p, c, h) in enumerate(run, 1):
        streak = streak + 1 if p == prev else 1
        prev = p
        if (
            t == 16
            or (mode == "Learned" and h > 0)
            or (mode == "Confidence" and c >= k)
            or (mode == "Stability" and streak >= k)
            or (mode == "Rules" and valid(q, p))
        ):
            return t, p


def tune():
    data = traces("validation")
    thresholds = {"Fixed": 16, "Rules": None, "Learned": 0}
    results = []
    for m, grid in [
        ("Stability", range(2, 7)),
        ("Confidence", [i / 1000 for i in range(800, 1000)]),
    ]:
        choices = []
        for k in grid:
            pairs = [decide(r["question"], run, m, k) for r, run in data]
            good = sum(p == r["answer"] for (t, p), (r, run) in zip(pairs, data))
            avg = statistics.mean(t for t, p in pairs)
            results.append(dict(mode=m, k=k, solved=good, steps=avg))
            choices.append((-good, avg, k))
        thresholds[m] = min(choices)[2]
        print(m, min(choices))
    write("validation-grid.csv", results)
    (CONFIGS / "thresholds.json").write_text(json.dumps(thresholds, indent=2))


def analyse():
    thresholds = json.loads((CONFIGS / "thresholds.json").read_text())
    data = traces("custom")
    raw = []
    summary = []
    curves = []
    for i, (r, run) in enumerate(data):
        for m, k in thresholds.items():
            t, p = decide(r["question"], run, m, k)
            raw.append(
                dict(
                    id=i,
                    family=r["family"],
                    clues=r["clues"],
                    mode=m,
                    steps=t,
                    correct=int(p == r["answer"]),
                )
            )
    for clues in ["25", "30", "35", "40", "45", "All"]:
        group = [(r, run) for r, run in data if clues in ("All", r["clues"])]
        for t in range(16):
            solved = sum(run[t][0] == r["answer"] for r, run in group)
            curves.append(
                dict(
                    clues=clues,
                    step=t + 1,
                    solved=solved,
                    accuracy=100 * solved / len(group),
                )
            )
        for m in thresholds:
            items = [r for r in raw if r["mode"] == m and clues in ("All", r["clues"])]
            solved = sum(r["correct"] for r in items)
            summary.append(
                dict(
                    clues=clues,
                    mode=m,
                    n=len(items),
                    solved=solved,
                    accuracy=100 * solved / len(items),
                    mean_steps=statistics.mean(r["steps"] for r in items),
                )
            )
    write("decisions.csv", raw)
    write("scores.csv", summary)
    write("curves.csv", curves)
    for x in summary[-5:]:
        print(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["tune", "analyse"])
    if parser.parse_args().command == "tune":
        tune()
    else:
        analyse()
