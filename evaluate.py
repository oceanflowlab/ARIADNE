"""Score ScanRefer boxes or Nr3D object IDs, counting absent predictions as misses."""

import argparse
from pathlib import Path

from grounding.data import indexed_records, references
from grounding.evaluation import evaluate
from grounding.recorder import Recorder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--predictions", required=True, type=Path)
    cli.add_argument("--references", required=True, type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--case-indices", type=int, nargs="+")
    args = cli.parse_args()
    truth = references(args.references)
    if args.case_indices is not None:
        truth = {i: truth[i] for i in args.case_indices}
    rows, summary = evaluate(indexed_records(args.predictions), truth)
    out = Recorder(args.output)
    out.save("results.json", rows)
    out.save("summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
