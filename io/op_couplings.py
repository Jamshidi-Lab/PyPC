"""Helpers to extract kappa and lambda couplings from PyPC operator (.op) files.

This module provides convenience functions that parse the on-diagonal linear
couplings (kappa) and off-diagonal quadratic couplings (lambda) that are written
by :class:`PyPC.io.Operator` into its `.op` files.
"""

from __future__ import annotations

import argparse
import re
from typing import List, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Patterns & regexes
# ---------------------------------------------------------------------------

KAPPA_START_PATTERN = (
    r"###\s*On-diagonal linear coupling constants \(kappa\) \(in eV\)\s*###"
)
KAPPA_END_PATTERNS = [
    r"###\s*Off-diagonal quadratic coupling constants \(lambda\) \(in eV\)\s*###",
    r"END-PARAMETER-SECTION",
    r"end-parameter-section",
]

LAMBDA_START_PATTERN = (
    r"###\s*Off-diagonal quadratic coupling constants \(lambda\) \(in eV\)\s*###"
)
LAMBDA_END_PATTERN = r"END-PARAMETER-SECTION|end-parameter-section"

# kappa line example:
# kappa24_6      =    0.000000 , ev
# K24_6          =    0.000000 , ev
KAPPA_LINE_REGEX = re.compile(
    r"(?:kappa|k)\s*(\d+)\s*_(\d+)\s*=\s*([+-]?\d*\.?\d+(?:[Ee][+-]?\d+)?)",
    re.IGNORECASE,
)

# lambda line example:
# lambda23_24_1  = -0.0000006 , ev
# L23_24_1       = -0.0000006 , ev
LAMBDA_LINE_REGEX = re.compile(
    r"(?:lambda|l)\s*(\d+)\s*_(\d+)\s*_(\d+)\s*=\s*([+-]?\d*\.?\d+(?:[Ee][+-]?\d+)?)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Kappa helpers
# ---------------------------------------------------------------------------

def extract_kappa_section(text: str) -> str:
    """Extract the text block containing the kappa constants."""
    start_match = re.search(KAPPA_START_PATTERN, text)
    if not start_match:
        raise ValueError("Could not find kappa section start header in file.")

    start_idx = start_match.end()

    # Find the earliest end marker after the start
    end_idx_candidates: List[int] = []
    for pattern in KAPPA_END_PATTERNS:
        m = re.search(pattern, text[start_idx:])
        if m:
            end_idx_candidates.append(start_idx + m.start())

    if end_idx_candidates:
        end_idx = min(end_idx_candidates)
    else:
        # If no end marker, assume until EOF
        end_idx = len(text)

    return text[start_idx:end_idx]


def parse_kappa_block(block: str) -> pd.DataFrame:
    """Parse the kappa block into a DataFrame (transposed matrix)."""
    entries = []

    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue

        m = KAPPA_LINE_REGEX.search(line)
        if not m:
            continue

        i_str, j_str, val_str = m.groups()
        i = int(i_str)
        j = int(j_str)
        val = float(val_str)

        entries.append((i, j, val))

    if not entries:
        raise ValueError("No kappa entries found in the kappa section.")

    # Unique sorted indices
    i_values = sorted({i for i, _, _ in entries})
    j_values = sorted({j for _, j, _ in entries})

    # Build matrix with i as rows, j as columns
    df = pd.DataFrame(index=i_values, columns=j_values, dtype=float)

    for i, j, val in entries:
        df.at[i, j] = val

    # Return transpose: rows are j, columns are i
    df_kappa = df.T
    df_kappa.columns.name = "i"

    return df_kappa


# ---------------------------------------------------------------------------
# Lambda helpers
# ---------------------------------------------------------------------------

def extract_lambda_section(text: str) -> str:
    """Extract the text block containing the lambda constants."""
    start_match = re.search(LAMBDA_START_PATTERN, text)
    if not start_match:
        raise ValueError("Could not find lambda section start header in file.")

    start_idx = start_match.end()

    end_match = re.search(LAMBDA_END_PATTERN, text[start_idx:])
    if end_match:
        end_idx = start_idx + end_match.start()
    else:
        end_idx = len(text)

    return text[start_idx:end_idx]


def parse_lambda_block(block: str) -> pd.DataFrame:
    """
    Parse the lambda block into a DataFrame.

    lambda{a}_{b}_{c} -> column name f"{min(a,b)}&{max(a,b)}", row index = c.
    Missing entries are filled with 0.0.
    """
    entries: List[Tuple[int, int, int, float]] = []

    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue

        m = LAMBDA_LINE_REGEX.search(line)
        if not m:
            continue

        a_str, b_str, c_str, val_str = m.groups()
        a = int(a_str)
        b = int(b_str)
        c = int(c_str)
        val = float(val_str)

        # normalize order so columns are like "22&23" and not sometimes "23&22"
        i = min(a, b)
        j = max(a, b)
        entries.append((i, j, c, val))

    if not entries:
        raise ValueError("No lambda entries found in the lambda section.")

    # Collect sorted unique c and unique (i, j) pairs
    c_values = sorted({c for _, _, c, _ in entries})
    pair_values = sorted({(i, j) for i, j, _, _ in entries})

    col_labels = [f"{i}&{j}" for (i, j) in pair_values]

    # Initialize DataFrame with zeros
    df_lambda = pd.DataFrame(
        0.0,
        index=c_values,
        columns=col_labels,
        dtype=float,
    )

    # Fill in values
    for i, j, c, val in entries:
        col = f"{i}&{j}"
        df_lambda.at[c, col] = val

    return df_lambda


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_kappa_df(path: str) -> pd.DataFrame:
    """Read an operator file and return the kappa DataFrame."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    kappa_block = extract_kappa_section(text)
    df_kappa = parse_kappa_block(kappa_block)
    return df_kappa


def load_lambda_df(path: str) -> pd.DataFrame:
    """Read an operator file and return the lambda DataFrame."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    lambda_block = extract_lambda_section(text)
    df_lambda = parse_lambda_block(lambda_block)
    return df_lambda


def load_couplings(path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function: read a single operator file and return
    ``(df_kappa, df_lambda)``.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    kappa_block = extract_kappa_section(text)
    lambda_block = extract_lambda_section(text)

    df_kappa = parse_kappa_block(kappa_block)
    df_lambda = parse_lambda_block(lambda_block)

    return df_kappa, df_lambda


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract kappa and lambda matrices from a PyPC .op file "
        "into pandas DataFrames."
    )
    parser.add_argument("path", help="Path to the .op file")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Print the resulting DataFrames to stdout",
    )
    return parser


def main() -> None:
    parser = _build_cli_parser()
    args = parser.parse_args()

    df_kappa, df_lambda = load_couplings(args.path)

    if args.show:
        print("df_kappa (transpose of kappa[i,j]):")
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            print(df_kappa)
        print("\n" + "=" * 80 + "\n")
        print("df_lambda (columns a&b, rows c):")
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            print(df_lambda)


if __name__ == "__main__":
    main()

