"""
Representative PIM1 ligand pairs for Fig. 2c: low STRIPES similarity, low ECFP
similarity and a large ΔpKi — the discordant-similarity examples in the figure.

Reads the all-vs-all table written by
STRIPES_similarity/similarity_function_hungarian.py and prints (optionally
saves) the selected pairs.
"""
import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

pd.set_option('display.max_colwidth', None)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--similarity_csv",
    default=str(_REPO_ROOT / 'STRIPES_similarity' / 'results' / 'PIM1' / 'results.csv'),
    help="All-vs-all similarity CSV for PIM1 (default: %(default)s).",
)
parser.add_argument(
    "--max_stripes_sim", type=float, default=0.3,
    help="Keep pairs with STRIPES similarity below this (default: %(default)s).",
)
parser.add_argument(
    "--max_ecfp_sim", type=float, default=0.10,
    help="Keep pairs with ECFP Tanimoto below this (default: %(default)s).",
)
parser.add_argument(
    "--dpki_range", type=float, nargs=2, default=[2.35, 2.45],
    help="Keep pairs whose |ΔpKi| falls in this range (default: %(default)s).",
)
parser.add_argument(
    "--output", default=None,
    help="Optional CSV path for the selected pairs.",
)
args = parser.parse_args()

csv_path = Path(args.similarity_csv)
if not csv_path.is_file():
    raise SystemExit(
        f"Similarity table not found: {csv_path}\n"
        f"Pass --similarity_csv <the --output you gave "
        f"STRIPES_similarity/similarity_function_hungarian.py>."
    )

df = pd.read_csv(csv_path)
df = df[df['smiles1'] != df['smiles2']]


def ecfp_tanimoto(smi1, smi2, radius=2, nbits=2048):
    mol1 = Chem.MolFromSmiles(smi1)
    mol2 = Chem.MolFromSmiles(smi2)
    if mol1 is None or mol2 is None:
        return None
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius=radius, nBits=nbits)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius=radius, nBits=nbits)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


df['tanimoto_ecfp4'] = df.apply(
    lambda row: ecfp_tanimoto(row['smiles1'], row['smiles2']), axis=1
)

dpki = (df['pKi1'] - df['pKi2']).abs()
selected = df[
    (df['similarity'] < args.max_stripes_sim)
    & (df['tanimoto_ecfp4'] < args.max_ecfp_sim)
    & (dpki > args.dpki_range[0])
    & (dpki < args.dpki_range[1])
]

print(f"Pairs in table: {len(df)}")
print(
    f"Selected (STRIPES < {args.max_stripes_sim}, ECFP < {args.max_ecfp_sim}, "
    f"|ΔpKi| in {tuple(args.dpki_range)}): {len(selected)}"
)
if len(selected):
    print(
        selected[['smiles1', 'smiles2', 'similarity', 'tanimoto_ecfp4',
                  'pKi1', 'pKi2']].to_string(index=False)
    )
else:
    print("No pair matches these thresholds — relax them with the CLI options above.")

if args.output:
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")
