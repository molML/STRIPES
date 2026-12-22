import argparse

import pandas as pd
from pathlib import Path
from rdkit import Chem

_REPO_ROOT = Path(__file__).resolve().parent.parent


def to_canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add a can_smiles (RDKit-canonical) column to a dataset CSV, in place."
    )
    parser.add_argument(
        "--dataset", default=str(_REPO_ROOT / "data" / "PPAR" / "dataset.csv"),
        help="Path to the dataset CSV with a 'smiles' column (default: %(default)s).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Write here instead of overwriting the input.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise SystemExit(f"Dataset not found: {dataset_path}")
    out_path = Path(args.output) if args.output else dataset_path

    df = pd.read_csv(dataset_path)
    if "smiles" not in df.columns:
        raise SystemExit(
            f"Column 'smiles' not found in {dataset_path}. Available: {list(df.columns)}"
        )

    df["can_smiles"] = df["smiles"].apply(to_canonical_smiles)

    n_failed = df["can_smiles"].isna().sum()
    if n_failed > 0:
        print(f"Warning: {n_failed} SMILES could not be parsed and were set to None.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
