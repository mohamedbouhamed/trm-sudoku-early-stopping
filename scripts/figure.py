"""Build the README figure directly from the saved 16-step trajectories."""

from src.paths import ROOT
from src.policy import traces


def main():
    records = traces("custom")
    scores = [
        100 * sum(r["answer"] == run[i][0] for r, run in records) / len(records)
        for i in range(16)
    ]
    peak = scores.index(max(scores))
    points = [(80 + 54 * i, 350 - 4.6 * (v - 50)) for i, v in enumerate(scores)]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" viewBox="0 0 1000 420">',
        "<title>Exact matches at each step on 2,500 generated Sudoku puzzles</title>",
        '<rect width="1000" height="420" fill="#F4F8FA"/>',
        '<g font-family="Arial, sans-serif" fill="#102441">',
        '<text x="25" y="40" font-weight="bold" font-size="26">How often is the grid correct at each step?</text>',
        '<text x="25" y="71" font-size="19">2,500 generated puzzles  ·  Exact matches across all 81 cells</text>',
    ]
    for v in range(50, 101, 10):
        y = 350 - 4.6 * (v - 50)
        svg.append(f'<path d="M80 {y}H940" stroke="#CEDCE2"/>')
        svg.append(
            f'<text x="69" y="{y + 6}" text-anchor="end" font-size="17">{v}%</text>'
        )
    xy = " ".join(f"{x},{y:.2f}" for x, y in points)
    svg.append(
        f'<polyline points="{xy}" stroke="#007766" stroke-width="4" fill="none"/>'
    )
    for i, (x, y) in enumerate(points):
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="#007766"/>')
        svg.append(
            f'<text x="{x}" y="377" text-anchor="middle" font-size="17">{i + 1}</text>'
        )
    for i, offset in [(peak, -24), (15, 35)]:
        x, y = points[i]
        svg.append(
            f'<text x="{x}" y="{y + offset:.2f}" text-anchor="middle" font-size="21" font-weight="bold" fill="#00584E">{scores[i]:.2f}%</text>'
        )
    svg += [
        '<text x="485" y="407" font-size="18" text-anchor="middle">Refinement step</text>',
        "</g></svg>",
    ]
    (ROOT / "figures" / "accuracy.svg").write_text(
        "\n".join(svg) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
