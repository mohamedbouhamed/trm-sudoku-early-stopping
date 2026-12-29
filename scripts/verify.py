import csv
import random

from src.paths import DATA, ROOT, RUNS
from src.policy import read
from src.solver import solve


def main():
    RUNS.mkdir(exist_ok=True)
    rows = read(DATA / "custom.csv")
    assert len(rows) == 2500 and len(set(r["question"] for r in rows)) == 2500
    assert len(set(r["answer"] for r in rows)) == 500
    used = {
        r["question"]
        for file in [RUNS / "exchange.csv", ROOT / "test250k.csv"]
        for r in read(file)
    }
    for j, r in enumerate(rows):
        q = r["question"]
        assert q not in used and solve(q) == r["answer"]
        assert 81 - q.count(".") == int(r["clues"]) == 45 - 5 * (j % 5)
        assert int(r["family"]) == j // 5
        if j % 5:
            assert rows[j - 1]["answer"] == r["answer"] and all(
                b == "." or a == b for a, b in zip(rows[j - 1]["question"], q)
            )
        used.add(q)
    rng = random.Random(73)
    with (DATA / "validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "question", "answer"])
        for level in ["easy", "medium", "hard", "diabolical"]:
            bank = (ROOT / "exchange-bank" / (level + ".txt")).read_text().splitlines()
            for line in rng.sample(bank, 32):
                q = line.split()[1].replace("0", ".")
                assert q not in used
                used.add(q)
                w.writerow([level, q, solve(q)])
    print("Verified 2500 paired puzzles and 128 validation puzzles")


if __name__ == "__main__":
    main()
