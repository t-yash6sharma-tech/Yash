from pyspark.sql import functions as F


# =========================
# Common code (same style)
# =========================
edc_cols = {c.lower(): c for c in df_edc_base_path.columns}
channel_cols = {c.lower(): c for c in df_channel_map_path.columns}
edc_mid_col = edc_cols.get("mid", "mid")
edc_device_col = edc_cols.get("device_serial_no", "device_serial_no")
edc_status_col = edc_cols.get("final_status", "final_status")
edc_deployed_col = edc_cols.get("deployed_date", "deployed_date")
ch_pg_mid_col = channel_cols.get("pg_mid", "pg_mid")
ch_channel_col = channel_cols.get("channel", "channel")


df_edc_base = (
        df_edc_base_path.alias("edc_base")
        .join(
            F.broadcast(df_channel_map_path.alias("channel_map")),
            F.lower(F.col(f"edc_base.{edc_mid_col}")) == F.lower(F.col(f"channel_map.{ch_pg_mid_col}")),
            "inner",
        )
        .where(
            F.upper(F.col(f"channel_map.{ch_channel_col}")).isin(
                "SEMI ORGANISED", "ONLINE", "RETAIL_EDC", "BANKING", "RETAIL_MM"
            )
        )
        .where(F.lower(F.col(f"edc_base.{edc_status_col}")).isin("active", "replacement", "upgrade"))
        .select(
            F.col(f"edc_base.{edc_mid_col}").alias("mid"),
            F.col(f"edc_base.{edc_device_col}").alias("device_serial_no"),
            F.col(f"edc_base.{edc_deployed_col}").alias("deployed_date"),
        )
        .distinct()
    )
base_edc_no_deployed_df = df_edc_base.select("mid", "device_serial_no")
bind_base_df = base_edc_no_deployed_df.select("mid").distinct()


# =========================
# Query 1 extraction
# =========================
# recent_active_mids AS (
#   SELECT DISTINCT mid
#   FROM cdo.<txn_table>
#   WHERE date(dt) >= current_date - INTERVAL '7' DAY
#     AND gtv/txn > 1
#     AND dl_last_updated <= current_date
#     AND device_serial_no IS NOT NULL
# )
recent_active_mids_df = (
        df_txn_base_path
        .filter(F.to_date(F.col("dt")) >= F.date_sub(F.current_date(), 7))
        .filter(F.col("split_field_dl_last_updated") <= F.current_date())
        .filter((F.when(F.col("txn") != 0, F.col("gtv") / F.col("txn")) > 1) & F.col("device_serial_no").isNotNull())
        .select("mid")
        .distinct()
    )


# SELECT b.mid
# FROM bind_base b
# LEFT JOIN recent_active_mids r ON lower(b.mid) = lower(r.mid)
# WHERE r.mid IS NULL
query_1_df = (
        bind_base_df.alias("b")
        .join(
            recent_active_mids_df.alias("r"),
            F.lower(F.col("b.mid")) == F.lower(F.col("r.mid")),
            "left",
        )
        .where(F.col("r.mid").isNull())
        .select(F.col("b.mid").alias("mid"))
    )
