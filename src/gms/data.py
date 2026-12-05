"""Loading and cleaning the raw sales-transaction data.

Every cleaning rule is explicit and *counted*, so the audit table can be reported
(and so you can explain every row that was dropped in a viva or interview).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import HOME_COUNTRY, RAW_CSV


def load_raw(path: str | Path = RAW_CSV) -> pd.DataFrame:
    """Read the Kaggle 'online shop business' CSV with correct dtypes.

    * ``TransactionNo`` and ``ProductNo`` stay *strings* - they are identifiers, and
      product codes such as ``85123A`` carry meaningful letters (the original notebook
      stripped them with ``\\D`` which silently merged different products).
    * ``Date`` is stored month/day/year.
    """
    df = pd.read_csv(path, dtype={"TransactionNo": "string", "ProductNo": "string"})
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return df


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cleaning rules and return ``(clean_df, audit_table)``."""
    audit: list[tuple[str, int, int]] = []
    df = raw.copy()

    def log(step: str, before: int, after: int) -> None:
        audit.append((step, before - after, after))

    audit.append(("raw rows", 0, len(df)))

    n = len(df)
    df = df.drop_duplicates()
    log("exact duplicate rows", n, len(df))

    n = len(df)
    is_cancel = df["TransactionNo"].str.startswith("C")
    df = df[~is_cancel]
    log("cancellations (TransactionNo starts with 'C', negative quantity)", n, len(df))

    n = len(df)
    df = df.dropna(subset=["CustomerNo"])
    log("missing CustomerNo", n, len(df))

    n = len(df)
    df = df[(df["Price"] > 0) & (df["Quantity"] > 0)]
    log("non-positive price or quantity", n, len(df))

    df = df.copy()
    df["CustomerNo"] = df["CustomerNo"].astype("int64").astype("string")
    df["LineValue"] = df["Price"] * df["Quantity"]
    df["IsROW"] = (df["Country"] != HOME_COUNTRY).astype("int8")
    df = df.reset_index(drop=True)

    audit_df = pd.DataFrame(audit, columns=["step", "rows_removed", "rows_remaining"])
    return df, audit_df


def load_clean(path: str | Path = RAW_CSV) -> pd.DataFrame:
    """Convenience: raw -> clean in one call."""
    clean, _ = clean_transactions(load_raw(path))
    return clean
