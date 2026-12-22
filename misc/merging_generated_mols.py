import argparse
import glob
import os
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def heavy_atom_count(smiles: str) -> int:
    """Heavy atoms in a SMILES string, 0 if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumHeavyAtoms() if mol is not None else 0


def merge_unique_molecules(folder: str, min_heavy_atoms: int = 0) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(folder, "generated_*.csv"))
    if not csv_files:
        raise SystemExit(
            f"No 'generated_*.csv' in {folder}. Point --folder at "
            f"<results_dir>/<DATASET>_finetuned/comparison."
        )

    seen = set()
    unique_smiles = []
    n_too_small = 0

    for f in sorted(csv_files):
        df = pd.read_csv(f)
        if "canonical_smiles" not in df.columns:
            print(f"Skipping {f}: no canonical_smiles column")
            continue
        valid = df[df["canonical_smiles"].notna() & (df["canonical_smiles"] != "")]
        before = len(unique_smiles)
        for smi in valid["canonical_smiles"]:
            if smi in seen:
                continue
            if min_heavy_atoms and heavy_atom_count(smi) < min_heavy_atoms:
                n_too_small += 1
                continue
            seen.add(smi)
            unique_smiles.append(smi)
        print(f"{os.path.basename(f)}: +{len(unique_smiles) - before} new (total: {len(unique_smiles)})")

    if n_too_small:
        print(f"Dropped {n_too_small} molecule(s) with fewer than "
              f"{min_heavy_atoms} heavy atoms")
    return pd.DataFrame({"canonical_smiles": unique_smiles})


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge generation-sweep CSVs into a single deduplicated list of unique canonical SMILES."
    )
    parser.add_argument(
        "--folder", required=True,
        help="Directory containing 'generated_*.csv' files "
             "(e.g. results_fine/<DATASET>_finetuned/comparison).",
    )
    parser.add_argument(
        "--min-heavy-atoms", type=int, default=0, dest="min_heavy_atoms",
        help="Drop generated molecules with fewer heavy atoms than this. "
             "0 (default) keeps everything, as the published results did; the "
             "Fig. 3a analysis uses 10, which filters fragments such as 'C' or 'CC'.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    out_dir = Path(args.folder) / "all_generated_combined"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "all_unique_molecules.csv"

    unique_df = merge_unique_molecules(args.folder, args.min_heavy_atoms)
    unique_df.to_csv(out_path, index=False)

    print(f"\nSaved: {out_path}")
    print(f"Total unique molecules: {len(unique_df)}")
