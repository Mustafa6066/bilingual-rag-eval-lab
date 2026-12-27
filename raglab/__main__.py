"""Run: python -m raglab --data data --output results."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from .evaluation import run
from .report import render_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two offline bilingual passage retrievers.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--minimum-features", type=int, default=2)
    parser.add_argument("--minimum-score", type=float, default=2.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = run(args.data, minimum_features=args.minimum_features, minimum_score=args.minimum_score)
    # Small summary and compact JSON Lines preserve every case for error slicing.
    for method, model in result["models"].items():
        rows = model.pop("rows")
        with (args.output / f"{method}_cases.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output / "comparison.svg").write_text(render_svg(result), encoding="utf-8")
    for method, model in result["models"].items():
        print(f"{method}: {json.dumps(model['overall'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
