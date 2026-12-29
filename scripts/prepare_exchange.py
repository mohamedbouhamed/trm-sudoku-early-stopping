import csv
import random

from src.paths import ROOT, RUNS
from src.policy import read
from src.solver import solve


def main():
    RUNS.mkdir(exist_ok=True)
    rng = random.Random(42)
    old = {r["question"].replace("0", ".") for r in read(ROOT / "test250k.csv")}
    seen = set()
    with (RUNS / "exchange.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["level", "source_id", "rating", "question", "answer"])
        for level in ("easy", "medium", "hard", "diabolical"):
            bank = (ROOT / "exchange-bank" / (level + ".txt")).read_text().splitlines()
            for line in rng.sample(bank, 250):
                key, q, rating = line.split()
                q = q.replace("0", ".")
                assert len(q) == 81 and q not in old and q not in seen
                seen.add(q)
                out.writerow([level, key, rating, q, solve(q)])
            print(level, len(bank), len(seen), flush=True)


if __name__ == "__main__":
    main()
