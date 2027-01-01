# Can a tiny network reason too much?

**Mohamed Bouhamed and Ziyad Boumelki** · CentraleSupélec · Deep Learning 2026–2027

[View the A1 poster](Bouhamed_Boumelki_TRM_Poster.pdf) · [Original paper](https://arxiv.org/abs/2510.04871) · [Five-policy results](results/comparison.csv)

A Tiny Recursive Model (TRM) can find a correct Sudoku solution and then change it. On 4,500 puzzles, **stopping after three identical predictions recovered all 511 solutions lost by step 16**. This rule used no Sudoku constraints. It kept all 3,621 solutions that were correct at step 16.

![Exact matches peak at 97.64% at step five and fall to 88.68% at step sixteen.](figures/accuracy.svg)

| Test sample | Puzzles | Step 16 | Three identical grids | First valid grid | Recovered |
|---|---:|---:|---:|---:|---:|
| Generated | 2,500 | 88.7% | 99.6% | 99.6% | 273 |
| Sudoku Exchange | 1,000 | 84.4% | 97.3% | 97.3% | 129 |
| Sudoku-Extreme | 1,000 | 56.0% | 66.9% | 66.9% | 109 |

Stability and validity solved the same 4,132 puzzles. Stability can still fail. On Sudoku-Extreme it accepted five wrong grids before step 16. All five were also wrong at step 16. The best fixed step depended on the sample. Accuracy peaked at step 5 on our generated puzzles and at step 16 on Sudoku-Extreme.

[Read the four-page project report (PDF)](docs/Bouhamed_Boumelki_TRM_Report.pdf)

## Verify the results

Run this command from the repository root with Python 3.10 or later. Replay uses the standard library and the recorded predictions. It requires no model download or GPU.

```sh
python3 replay.py --check
```

The last line should read `Poster totals verified.` The script compares individual puzzles, so equal accuracy alone cannot pass the check if the two rules solve different puzzles.

## Explore the project

| Folder | Contents |
|---|---|
| [src](src/) | Stopping policies, the Sudoku solver, inference and timing |
| [scripts](scripts/) | Puzzle generation, external evaluation and figure generation |
| [configs](configs/) | Model parameters and selected thresholds |
| [data](data/) | Generated boards, validation puzzles and Exchange attribution |
| [results](results/) | Recorded predictions, timing measurements and policy comparison |
| [tests](tests/) | Policy and result checks with Python’s standard library |
| [docs](docs/reproduction.md) | Data formats, threshold selection and fresh runs on Apple Silicon |

## How the stopping rule works

The model reuses one two-layer network. Each outer step runs three cycles of six latent updates and one answer update. Our policy inspects the decoded grid after each outer step.

```mermaid
flowchart LR
    A[Sudoku puzzle] --> B[Run one TRM step]
    B --> C{Three identical grids in a row?}
    C -->|Yes| D[Return current grid]
    C -->|No| E{Step 16 reached?}
    E -->|Yes| D
    E -->|No| B
```

## What we tested

We studied Alexia Jolicoeur-Martineau's [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871). We used the [authors' implementation](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/tree/c01103738605ba39d1430519b1ee0c62f4c707f8) with a [community attention checkpoint at step 65,100](https://huggingface.co/yagizdevre/trm-sudoku-extreme-att/tree/56e0d4ac6d91671c60cc1314bfef6c3f620693f2). We kept all 6,828,034 parameters fixed. Our contribution is the data generation, stopping comparison, trajectory analysis and timing study. Whether any test puzzles appeared in the checkpoint's training data is unknown.

A prediction counts as correct only when all 81 digits match. A rule that never fires returns the step-16 prediction. The five policies on our generated puzzles were as follows.

| Policy | Condition | Exact match | Mean steps | Mean latency |
|---|---|---:|---:|---:|
| Fixed | Always run 16 steps | 88.68% | 16.00 | 423.80 ms |
| Learned | Positive halt logit | 95.32% | 1.73 | 41.58 ms |
| Confidence | Mean maximum StableMax probability on blank cells ≥ 0.916 | 96.76% | 1.74 | 41.66 ms |
| Stability | Three identical consecutive predictions | 99.60% | 3.72 | 95.33 ms |
| Validity | Preserve all clues and satisfy every row, column and box | 99.60% | 1.73 | 41.35 ms |

Accuracy and mean steps cover 2,500 puzzles. We timed the same 100 puzzles for every rule on an Apple M4 GPU with PyTorch MPS, one puzzle at a time. We randomized policy order after warm-up and synchronized the GPU. Mean latency improved by **4.4× for stability** and **10.2× for validity** relative to 16 steps on this hardware.

## Data and sampling

- **Generated.** We removed clues from 500 solved boards while preserving uniqueness. Each board contributes five nested puzzles with 25, 30, 35, 40 or 45 clues. These five observations are correlated. Keeping only boards that reached 25 clues introduces selection bias.
- **[Sudoku Exchange](https://github.com/grantm/sudoku-exchange-puzzle-bank/tree/d8c8ebaee0c08c412cfba96af1923dfa61c83317).** We sampled 250 puzzles from each of four difficulty levels with seed 42. On a separate 128-puzzle validation set (32 per level, seed 73), we selected the confidence threshold and stability window by maximizing exact matches, then minimizing steps. The [data license](data/EXCHANGE-DATA-LICENSE.txt) applies to the Exchange puzzles.
- **[Sudoku-Extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme).** We sampled 1,000 puzzles without replacement from the first 250,000 test rows with seed 42. The original download was partial. Our result describes this subset and checkpoint. The paper used a different evaluation setup.
