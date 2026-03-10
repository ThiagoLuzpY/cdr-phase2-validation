from __future__ import annotations

import numpy as np
import pandas as pd


def shuffle_state_ids_global(state_ids: np.ndarray, seed: int) -> np.ndarray:
    """
    Destroy all temporal structure by permuting state ids globally.
    Strongest possible null control.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(state_ids))
    return state_ids[idx].copy()


def shuffle_rows_global_df(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Shuffle rows of the dataframe.
    Preserves instantaneous coupling between variables but destroys temporal transitions.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    return df.iloc[idx].reset_index(drop=True)


def shuffle_columns_independently_df(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Shuffle each column independently.
    Destroys cross-variable coupling and temporal structure.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()

    for col in out.columns:
        values = out[col].values.copy()
        rng.shuffle(values)
        out[col] = values

    return out


def shuffle_week_blocks_df(df: pd.DataFrame, block_size: int = 168, seed: int = 0) -> pd.DataFrame:
    """
    Shuffle weekly blocks (168 hours).
    Preserves intra-week dynamics but destroys long temporal ordering.
    """
    rng = np.random.default_rng(seed)

    n = len(df)
    n_blocks = n // block_size

    blocks = [
        df.iloc[i * block_size:(i + 1) * block_size]
        for i in range(n_blocks)
    ]

    rng.shuffle(blocks)

    out = pd.concat(blocks, axis=0).reset_index(drop=True)

    # append remainder if exists
    remainder = df.iloc[n_blocks * block_size:]
    if len(remainder) > 0:
        out = pd.concat([out, remainder], axis=0).reset_index(drop=True)

    return out


def shuffle_within_hour_weektype_df(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Shuffle rows within seasonal strata:
    (hour of day, weekday/weekend).

    Preserves strong seasonality but destroys detailed dynamics.
    """
    rng = np.random.default_rng(seed)

    out = df.copy()

    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be DatetimeIndex for seasonal stratified shuffle")

    hours = out.index.hour
    weektype = (out.index.weekday < 5).astype(int)

    strata = {}

    for i in range(len(out)):
        key = (hours[i], weektype[i])
        strata.setdefault(key, []).append(i)

    new_df = out.copy()

    for key, idxs in strata.items():
        shuffled = idxs.copy()
        rng.shuffle(shuffled)

        new_df.iloc[idxs] = out.iloc[shuffled].values

    return new_df