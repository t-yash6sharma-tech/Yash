"""Reusable PySpark extraction blocks for merchant audience queries.

This module separates:
1) common reusable code (column resolution + reusable CTE builders), and
2) query-specific code (Query 1 from the provided SQL).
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
    """Common CTE: bind_base.

    SQL equivalent:
        SELECT DISTINCT mid
        FROM cdo.edc_final_business_base_snapshot_v3 a
        LEFT JOIN user_paytm_payments.offline_channel_mapping_for_ra b
            ON lower(a.mid) = lower(b.pg_mid)
        WHERE upper(b.channel) IN (...)
          AND lower(final_status) IN ('active', 'replacement', 'upgrade')
    """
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
    """Common CTE: recent_active_mids.

    SQL equivalent:
        SELECT DISTINCT mid
        FROM cdo.<txn_base>
        WHERE date(dt) >= current_date - INTERVAL 'X' DAY
          AND gtv/txn > 1
          AND dl_last_updated <= current_date
          AND device_serial_no IS NOT NULL
    """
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


def query_1_inactive_vs_recent_active(
    df_edc_base: DataFrame,
    df_channel_map: DataFrame,
    df_txn_base: DataFrame,
    lookback_days: int = 7,
) -> DataFrame:
    """Query 1 extraction.

    Returns mids from bind_base that are not in recent_active_mids.
    """
    bind_base_df = build_bind_base(df_edc_base, df_channel_map)
    recent_active_mids_df = build_recent_active_mids(df_txn_base, lookback_days)

    bind_l = bind_base_df.select("mid", F.lower(F.col("mid")).alias("mid_key"))
    recent_l = recent_active_mids_df.select(F.lower(F.col("mid")).alias("mid_key")).distinct()

    return bind_l.join(recent_l, "mid_key", "left_anti").select("mid")


__all__ = [
    "build_bind_base",
    "build_recent_active_mids",
    "query_1_inactive_vs_recent_active",
]
