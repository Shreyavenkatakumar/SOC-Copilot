"""Run Phase I: parse -> features -> train -> evaluate."""

import argparse
import logging
import sys

from soc_copilot import config
from soc_copilot.detectors import train_detectors
from soc_copilot.evaluate import evaluate
from soc_copilot.features import extract_features
from soc_copilot.fusion import fuse
from soc_copilot.parsing import parse_logs
from soc_copilot.split import make_split

STEPS = ["parse", "features", "train"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", choices=STEPS, default="parse",
                        help="skip earlier steps and reuse their files")
    start = STEPS.index(parser.parse_args().start)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", stream=sys.stdout)

    needed = [config.LABELS] + ([config.HDFS_LOG] if start == 0 else [])
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        sys.exit("Missing input file(s): " + ", ".join(missing))

    if start <= 0:
        parse_logs()
    if start <= 1:
        extract_features()
        make_split()
    predictions = fuse(train_detectors())
    predictions.to_csv(config.PREDICTIONS, index=False)
    evaluate(predictions)


if __name__ == "__main__":
    main()
