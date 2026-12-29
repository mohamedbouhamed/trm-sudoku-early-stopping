"""Reproduce the tables from recorded model outputs using only standard Python."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from src.paths import CONFIGS, RESULTS
from src.policy import decide, read, traces, valid, write

SOURCES = {"Exchange": "exchange", "Extreme": "trm1000"}


def signals(question, answer, predictions):
    """Scoring is separate from the two stopping conditions."""
    assert len(predictions) == 16
    return {
        "correct": "".join("1" if p == answer else "0" for p in predictions),
        "valid": "".join("1" if valid(question, p) else "0" for p in predictions),
        "same": "".join(
            "1" if i and p == predictions[i - 1] else "0"
            for i, p in enumerate(predictions)
        ),
    }


def compress(folder):
    """Save only step-level indicators for the two external samples."""
    records = []
    for name, prefix in SOURCES.items():
        cases = {}
        with (folder / (prefix + "-predictions.csv")).open(newline="") as stream:
            for r in csv.DictReader(stream):
                q, a, seq = cases.setdefault(
                    r["index"], (r["question"], r["answer"], [])
                )
                assert q == r["question"] and a == r["answer"]
                assert len(seq) + 1 == int(r["step"])
                seq.append(r["prediction"])
        assert len(cases) == 1000
        for key, (q, a, seq) in cases.items():
            records.append(dict(dataset=name, index=key, **signals(q, a, seq)))
    write("external.csv", records)


def compare(name, rows, window):
    if not 2 <= window <= 16:
        raise ValueError("Stability window must be between 2 and 16")
    # Two adjacent equalities mean three identical predictions when window = 3.
    fixed, stable, valid_set, ever = set(), set(), set(), set()
    wrong_early = 0
    for i, row in enumerate(rows):
        hits = row["correct"]
        assert all(
            len(row[k]) == 16 and set(row[k]) <= {"0", "1"}
            for k in ("correct", "valid", "same")
        )
        start = row["same"].find("1" * (window - 1))
        s = start + window - 2 if start >= 0 else 15
        v = row["valid"].find("1")
        if v == -1:
            v = 15
        if hits[15] == "1":
            fixed.add(i)
        if hits[s] == "1":
            stable.add(i)
        elif s < 15:
            wrong_early += 1
        if hits[v] == "1":
            valid_set.add(i)
        if "1" in hits:
            ever.add(i)
    curve = [sum(r["correct"][t] == "1" for r in rows) for t in range(16)]
    print(
        f"{name}: exact matches by step {curve}, peak step {curve.index(max(curve)) + 1}"
    )
    print(
        f"  N={len(rows)}, fixed={len(fixed)}, stability={len(stable)}, validity={len(valid_set)}"
    )
    print(
        f"  recovered={len(stable - fixed)}, regressions={len(fixed - stable)}, "
        f"wrong early exits={wrong_early}, same solved cases={stable == valid_set}"
    )
    return (
        len(rows),
        len(fixed),
        len(stable),
        len(ever - fixed),
        len(stable - fixed),
        len(fixed - stable),
        wrong_early,
        len(stable ^ valid_set),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compress", type=Path, help="Rebuild external.csv from fresh prediction files"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check against published poster totals"
    )
    args = parser.parse_args()
    if args.compress:
        compress(args.compress)
    data = traces("custom")
    times = read(RESULTS / "latency.csv")
    thresholds = json.loads((CONFIGS / "thresholds.json").read_text())
    baseline = mean(float(r["ms"]) for r in times if r["mode"] == "Fixed")
    print("Generated puzzles, all five policies")
    for method, threshold in thresholds.items():
        results = [decide(r["question"], seq, method, threshold) for r, seq in data]
        correct = sum(p == r["answer"] for (_, p), (r, _) in zip(results, data))
        timing = [r for r in times if r["mode"] == method]
        assert len(timing) == len({r["id"] for r in timing}) == 100
        ms = mean(float(r["ms"]) for r in timing)
        print(
            f"{method:11} {correct}/{len(data)} ({100 * correct / len(data):.2f}%)  "
            f"{mean(t for t, _ in results):.2f} steps  {ms:.2f} ms  {baseline / ms:.1f}x"
        )
    groups = {
        "Generated": [
            signals(r["question"], r["answer"], [p for p, _, _ in seq])
            for r, seq in data
        ]
    }
    external = read(RESULTS / "external.csv")
    for name in SOURCES:
        groups[name] = [r for r in external if r["dataset"] == name]
        assert len({r["index"] for r in groups[name]}) == len(groups[name]) == 1000
    stats = [
        compare(name, rows, thresholds["Stability"]) for name, rows in groups.items()
    ]
    total = tuple(map(sum, zip(*stats)))
    print(
        f"All {total[0]} puzzles: {total[1]} fixed, {total[2]} stable, {total[4]} recovered."
    )
    if args.check:
        if total != (4500, 3621, 4132, 511, 511, 0, 5, 0) or [r[4] for r in stats] != [
            273,
            129,
            109,
        ]:
            raise SystemExit(
                "Results differ from the poster. Check data and model settings."
            )
        print("Poster totals verified.")


if __name__ == "__main__":
    main()
