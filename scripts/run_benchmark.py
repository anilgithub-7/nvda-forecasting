"""Run the benchmark and write results/benchmark.csv.

    python scripts/run_benchmark.py --folds 5 --epochs 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nvda_forecasting import data, evaluate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default=data.TICKER)
    ap.add_argument("--start", default=data.START)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-train", type=int, default=750)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-prophet", action="store_true",
                    help="skip the price task; Prophet is slow to fit")
    args = ap.parse_args()

    print(f"Loading {args.ticker} from {args.start} ...")
    ds = data.load(args.ticker, args.start)
    print(f"  {len(ds)} usable rows, {ds.frame.index[0].date()} to "
          f"{ds.frame.index[-1].date()}\n")

    report = evaluate.run(
        ds, n_folds=args.folds, min_train=args.min_train,
        epochs=args.epochs, with_prophet=not args.no_prophet,
    )

    frame = report.frame()
    out = Path(__file__).resolve().parent.parent / "results" / "benchmark.csv"
    out.parent.mkdir(exist_ok=True)
    frame.to_csv(out, index=False)

    pd_opts = {"index": False, "float_format": lambda v: f"{v:.4f}"}
    print("=== RETURN TASK (can anything beat 'no change'?) ===")
    print(frame[frame.task == "return"].drop(columns=["task", "notes"]).to_string(**pd_opts))
    print(f"\n  majority class (always predict the commoner direction): "
          f"{report.majority:.4f}")
    print(f"  test observations: {report.n_test} over {report.n_folds} folds")

    price = frame[frame.task == "price"]
    if not price.empty:
        print("\n=== PRICE TASK (can Prophet beat persistence?) ===")
        print(price.drop(columns=["task", "directional"]).to_string(**pd_opts))

    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
