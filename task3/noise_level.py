import csv
from pathlib import Path

from task2.early_stopping import RESULTS as EMV_RESULTS, run


RESULTS = Path(__file__).resolve().parent / "results"


def main():
    with open(EMV_RESULTS / "summary.csv", encoding="utf-8") as f:
        baseline = {row["image"]: row for row in csv.DictReader(f) if row["sigma"] == "25"}

    rows = []
    for name in ["test1", "test2", "test3"]:
        rows.append(baseline[name])
        rows.append(run(name, sigma=50, results=RESULTS, save_checkpoints=False))

    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
