"""Reusable PySpark extraction blocks for GM merchant audience features.

This module keeps common CTE logic in one place and exposes GM-specific
wrappers so GM-14 and GM-15 can stay aligned.
"""

from __future__ import annotations

from typing import Iterable

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


_ALLOWED_CHANNELS = (
    "SEMI ORGANISED",
    "ONLINE",
    "RETAIL_EDC",
    "BANKING",
    "RETAIL_MM",
)

_ALLOWED_EDC_STATUS = ("active", "replacement", "upgrade")


def _resolve_col(df: DataFrame, candidates: Iterable[str]) -> str:
    """Return first matching column from candidates, case-insensitive."""
    col_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        resolved = col_map.get(candidate.lower())
        if resolved:
            return resolved
    raise ValueError(
        f"None of columns {list(candidates)} found in DataFrame columns {df.columns}"
    )


def build_bind_base(df_edc_base: DataFrame, df_channel_map: DataFrame) -> DataFrame:
    """Build bind_base CTE equivalent from EDC base + channel map."""
    edc_mid_col = _resolve_col(df_edc_base, ("mid",))
    edc_status_col = _resolve_col(df_edc_base, ("final_status",))
    ch_pg_mid_col = _resolve_col(df_channel_map, ("pg_mid",))
    ch_channel_col = _resolve_col(df_channel_map, ("channel",))

    return (
        df_edc_base.alias("a")
        .join(
            F.broadcast(df_channel_map.alias("b")),
            F.lower(F.col(f"a.{edc_mid_col}")) == F.lower(F.col(f"b.{ch_pg_mid_col}")),
            "inner",
        )
        .where(F.upper(F.col(f"b.{ch_channel_col}")).isin(*_ALLOWED_CHANNELS))
        .where(F.lower(F.col(f"a.{edc_status_col}")).isin(*_ALLOWED_EDC_STATUS))
        .select(F.col(f"a.{edc_mid_col}").alias("mid"))
        .distinct()
    )


def build_recent_active_mids(df_txn_base: DataFrame, lookback_days: int = 7) -> DataFrame:
    """Build recent_active_mids CTE equivalent from txn base."""
    if lookback_days <= 0:
        raise ValueError("lookback_days must be a positive integer")

    mid_col = _resolve_col(df_txn_base, ("mid",))
    dt_col = _resolve_col(df_txn_base, ("dt",))
    txn_col = _resolve_col(df_txn_base, ("txn",))
    gtv_col = _resolve_col(df_txn_base, ("gtv",))
    device_col = _resolve_col(df_txn_base, ("device_serial_no",))
    dl_col = _resolve_col(df_txn_base, ("split_field_dl_last_updated", "dl_last_updated"))

    return (
        df_txn_base
        .where(F.to_date(F.col(dt_col)) >= F.date_sub(F.current_date(), lookback_days))
        .where(F.to_date(F.col(dl_col)) <= F.current_date())
        .where(F.col(device_col).isNotNull())
        .where((F.col(txn_col) != 0) & ((F.col(gtv_col) / F.col(txn_col)) > 1))
        .select(F.col(mid_col).alias("mid"))
        .distinct()
    )


def inactive_merchant_mids(
    df_edc_base: DataFrame,
    df_channel_map: DataFrame,
    df_txn_base: DataFrame,
    lookback_days: int = 7,
) -> DataFrame:
    """Return merchants present in bind_base but absent from recent_active_mids."""
    bind_base_df = build_bind_base(df_edc_base, df_channel_map)
    recent_active_mids_df = build_recent_active_mids(df_txn_base, lookback_days)

    bind_l = bind_base_df.select("mid", F.lower(F.col("mid")).alias("mid_key"))
    recent_l = recent_active_mids_df.select(F.lower(F.col("mid")).alias("mid_key")).distinct()

    return bind_l.join(recent_l, "mid_key", "left_anti").select(
        F.col("mid").alias("merchant_id")
    )


def _with_yes_flag(df: DataFrame, flag_col: str) -> DataFrame:
    """Apply a static Yes flag column to merchant_id results."""
    return df.select("merchant_id").distinct().withColumn(flag_col, F.lit("Yes"))


def gm_14_inactive_merchant_features(
    df_edc_base: DataFrame,
    df_channel_map: DataFrame,
    df_txn_base: DataFrame,
    lookback_days: int = 7,
    flag_col: str = "inactive_merchant_flag",
) -> DataFrame:
    """GM-14 extraction: inactive merchants + Yes flag."""
    return _with_yes_flag(
        inactive_merchant_mids(
            df_edc_base=df_edc_base,
            df_channel_map=df_channel_map,
            df_txn_base=df_txn_base,
            lookback_days=lookback_days,
        ),
        flag_col,
    )


def gm_15_inactive_merchant_features(
    df_edc_base: DataFrame,
    df_channel_map: DataFrame,
    df_txn_base: DataFrame,
    lookback_days: int = 7,
    flag_col: str = "inactive_merchant_flag",
) -> DataFrame:
    """GM-15 extraction with the same logic as GM-14 by default."""
    return _with_yes_flag(
        inactive_merchant_mids(
            df_edc_base=df_edc_base,
            df_channel_map=df_channel_map,
            df_txn_base=df_txn_base,
            lookback_days=lookback_days,
        ),
        flag_col,
    )


__all__ = [
    "build_bind_base",
    "build_recent_active_mids",
    "inactive_merchant_mids",
    "gm_14_inactive_merchant_features",
    "gm_15_inactive_merchant_features",
]
