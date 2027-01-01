# Reproducing the Sudoku study

Run all commands from the repository root. The [main README](../README.md) describes the research question, data sources and headline results.

## Replay the recorded predictions

```sh
python3 -m unittest discover -s tests -v
python3 replay.py --check
```

These checks use the Python standard library. The replay compares individual puzzles and checks the recovered cases, regressions, incorrect early exits and agreement between the two main stopping rules.

- [custom.csv](../data/custom.csv) contains the generated puzzles and solutions. [custom-trace.csv](../results/custom-trace.csv) records predictions, confidence and halt logits for all 16 steps.
- [external.csv](../results/external.csv) stores three 16-character strings per external puzzle. Read them as text to keep leading zeros. Each bit records exact correctness, Sudoku validity or equality with the previous prediction. Only the last two signals drive stopping. The first equality bit is always zero.
- [latency.csv](../results/latency.csv) contains live timings. The replay script summarizes these measurements without running the model.
- To repeat threshold selection, run `python3 -m src.policy tune`. To regenerate the per-puzzle decisions, accuracy curves and scores by clue count, run `python3 -m src.policy analyse`. These commands write CSV and JSON outputs locally.

Run `python3 -m scripts.figure` to rebuild the [accuracy curve](../figures/accuracy.svg). The analysis writes decisions, scores and curves to `results/`. Tuning updates `configs/thresholds.json` and `results/validation-grid.csv`.

## Optional fresh inference on Apple Silicon

Use a separate checkout for fresh runs because the scripts replace local result files. The original runs used Python 3.14, bfloat16 and PyTorch MPS. Download the [community checkpoint](https://huggingface.co/yagizdevre/trm-sudoku-extreme-att/tree/56e0d4ac6d91671c60cc1314bfef6c3f620693f2) file `model.pt` as `sudoku-att.pt` in the repository root. The weights and third-party repositories are separate downloads.

```sh
git clone https://github.com/SamsungSAILMontreal/TinyRecursiveModels.git official-trm
git -C official-trm checkout c01103738605ba39d1430519b1ee0c62f4c707f8
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.infer validation custom
python3 -m src.policy tune
python3 -m src.policy analyse
.venv/bin/python -m src.bench
python3 replay.py
```

To rebuild the generated boards separately, use Apple clang with libc++ and run `clang++ -std=c++17 -O3 scripts/generate.cpp -o generate` followed by `./generate > regenerated.csv`. Random shuffling can vary by C++ standard library.

For the external sets, save the [Sudoku-Extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) test CSV header and first 250,000 data rows as `test250k.csv` with the original row order. Run the following after the environment setup above. The verification script also regenerates the validation puzzles.

```sh
git clone https://github.com/grantm/sudoku-exchange-puzzle-bank.git exchange-bank
git -C exchange-bank checkout d8c8ebaee0c08c412cfba96af1923dfa61c83317
python3 -m scripts.prepare_exchange
python3 -m scripts.verify
.venv/bin/python -m scripts.run_external exchange --device mps
.venv/bin/python -m scripts.run_external extreme --device mps
python3 replay.py --compress runs
```

Fresh runs can vary with hardware and numerical precision. The published [comparison](../results/comparison.csv) is a snapshot of the original run.
