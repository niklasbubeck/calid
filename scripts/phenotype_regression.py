import argparse
import os

import numpy as np
import pandas as pd


def compute_mae_stats(csv_path: str):
    """
    Load a Phenotype-Regression_results.csv file and compute MAE per phenotype.

    Assumes column naming pattern: <phenotype>_target and <phenotype>_pred.
    """
    df = pd.read_csv(csv_path)

    # Identify phenotype base names from *_target columns
    target_cols = [c for c in df.columns if c.endswith("_target")]
    if not target_cols:
        raise ValueError("No '*_target' columns found in CSV.")

    phenotypes = [c[:-7] for c in target_cols]  # strip '_target'

    results = []
    for pheno in phenotypes:
        t_col = f"{pheno}_target"
        p_col = f"{pheno}_pred"
        if t_col not in df.columns or p_col not in df.columns:
            continue

        errors = (df[p_col] - df[t_col]).abs()
        mae_mean = errors.mean()
        mae_std = errors.std(ddof=1)
        results.append((pheno, mae_mean, mae_std))

    if not results:
        raise ValueError("No phenotype target/prediction pairs found.")

    print(f"File: {csv_path}")
    print("Phenotype\tMAE_mean\tMAE_std")
    for pheno, m, s in results:
        print(f"{pheno}\t{m:.6f}\t{s:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Compute MAE stats for phenotype regression results.")
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to Phenotype-Regression_results.csv",
    )
    args = parser.parse_args()

    csv_path = args.csv
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    compute_mae_stats(csv_path)


if __name__ == "__main__":
    main()

