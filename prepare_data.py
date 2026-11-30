import argparse
import pandas as pd
from src.data_loader import DATA, load_dataset, chronological_split, verify_partitions

def main():
    parser = argparse.ArgumentParser(description="Prepare historical partitions without model training.")
    parser.add_argument("--csv", help="Optional original creditcard.csv path")
    args = parser.parse_args()
    paths = [DATA / name for name in ("train.csv", "validation.csv", "test.csv")]
    if all(p.exists() for p in paths):
        counts = verify_partitions([pd.read_csv(p) for p in paths])
        print("Existing partitions verified:", counts)
        return
    if any(p.exists() for p in paths):
        raise SystemExit("Partial partitions found; back them up and remove them before preparing again.")
    parts = chronological_split(load_dataset(args.csv))
    print("Verified partitions:", verify_partitions(parts))
    DATA.mkdir(exist_ok=True)
    for path, part in zip(paths, parts):
        part.to_csv(path, index=False, mode="x")
        print(path)

if __name__ == "__main__":
    main()
