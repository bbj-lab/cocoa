#!/usr/bin/env python3

"""
collects and collates different dataframes into a denormalized format
"""

import collections.abc
import fractions
import hashlib
import pathlib
from typing import Any, Literal

import polars as pl

from cocoa.configurable import Configurable


class Collator(Configurable):
    """
    collates raw tables into one frame of events, as configured;
    `save_all` writes meds.parquet and subject_splits.parquet
    """

    default_file = "collation.yaml"

    def __init__(
        self,
        collation_cfg: pathlib.Path | str | None = None,
        *,
        raw_data_home: pathlib.Path | str,
        processed_data_home: pathlib.Path | str,
        **kwargs: Any,
    ) -> None:
        super().__init__(collation_cfg, **kwargs)

        self.raw_data_home, self.processed_data_home = map(
            lambda p: pathlib.Path(p).expanduser().resolve(),
            [raw_data_home, processed_data_home],
        )
        self.processed_data_home.mkdir(parents=True, exist_ok=True)
        self.reference_frame: pl.LazyFrame | None = None
        self.splits: tuple[str, str, str] = ("train", "tuning", "held_out")
        self.tz = self.cfg.get("default_timezone", None) or "UTC"
        self.time_unit: Literal["ms", "us", "ns"]
        self.time_unit = self.cfg.get("default_time_unit", None) or "us"  # pl default
        if self.time_unit not in (units := ("ms", "us", "ns")):
            raise ValueError(
                f"default_time_unit={self.time_unit!r} must be one of {units}"
            )
        for k in ("max_lookback_days", "max_lookahead_days"):
            v = self.cfg.get(k, None)
            if not (v is None or (isinstance(v, (int, float)) and v >= 0)):
                raise ValueError(
                    f"{k}={v!r} must be a non-negative number of days or null"
                )
        # get_subject_splits reports a missing subject_splits, or fraction
        splits_cfg = self.cfg.get("subject_splits", None) or {}
        self.split_how = splits_cfg.get("how", None) or "time_based"
        if self.split_how not in (hows := ("time_based", "uniformly_random")):
            raise ValueError(
                f"subject_splits.how={self.split_how!r} must be one of {hows}"
            )
        fracs = {
            k: splits_cfg[k] for k in ("train_frac", "tuning_frac") if k in splits_cfg
        }
        for k, f in fracs.items():
            if isinstance(f, bool) or not isinstance(f, (int, float)) or f < 0:
                raise ValueError(
                    f"subject_splits.{k}={f!r} must be a non-negative number"
                )
        # summed as get_subject_splits cuts at them: exactly, as written
        if (total := sum(fractions.Fraction(str(f)) for f in fracs.values())) > 1:
            raise ValueError(
                f"subject_splits.train_frac + tuning_frac = {float(total):g} must be "
                "at most 1, the rest held out"
            )

        self.logger.info("Collator initialized...")
        self.logger.info(f"{self.raw_data_home=}")
        self.logger.info(f"{self.processed_data_home=}")

    @staticmethod
    def slightly_safer_eval(expr: str) -> Any:
        """
        performs eval on polars expressions;
        prevents some forms of accidental usage
        but is not secure against malicious input
        """
        return eval(
            expr,
            {"__builtins__": {"str": str, "int": int, "float": float, "bool": bool}},
            {"pl": pl},
        )

    @staticmethod
    def is_tz_aware(schema: pl.Schema, column: str) -> bool:
        """whether `column` already carries a timezone, i.e. denotes an instant"""
        return (
            isinstance(dtype := schema.get(column), pl.Datetime)
            and dtype.time_zone is not None
        )

    def parse_datetime(self, df: pl.LazyFrame, column: str) -> pl.LazyFrame:
        """
        parse a String `column` into a Datetime in `default_timezone`;
        a csv carries no schema, so its datetimes arrive as strings, and an
        offset-bearing one denotes an instant that has to be converted rather
        than localized -- str.to_datetime does both, but needs the target zone
        up front since a lazy plan cannot tell which kind it will read;
        any other dtype passes through untouched
        """
        if df.collect_schema().get(column) == pl.String:
            df = df.with_columns(
                pl.col(column)
                .str.to_datetime(
                    time_unit=self.time_unit, time_zone=self.tz, ambiguous="latest"
                )
                .alias(column)
            )
        return df

    def to_default_tz(self, df: pl.LazyFrame, column: str) -> pl.Expr:
        """
        expression converting `column` to the configured default_timezone;
        tz-aware columns are converted instant-preserving,
        tz-naive columns are localized to `default_timezone` (UTC if unset);
        an ambiguous local time takes the later instant and
        a local time skipped by a daylight-saving shift raises;
        either way the result carries `default_time_unit` precision ("us" if unset)
        """
        return (
            # convert_time_zone keeps whatever unit the source carried, so pin
            # it here; the naive branch pins it in the cast below
            pl.col(column)
            .dt.convert_time_zone(self.tz)
            .dt.cast_time_unit(self.time_unit)
            if self.is_tz_aware(df.collect_schema(), column)
            else (
                pl.col(column)
                .cast(pl.Datetime(time_unit=self.time_unit))
                .dt.replace_time_zone(time_zone=self.tz, ambiguous="latest")
            )
        )

    def load_table(
        self,
        *,
        table: str | None = None,
        frame: pl.LazyFrame | None = None,
        filter_expr: str | collections.abc.Sequence[str] | None = None,
        agg_expr: str | collections.abc.Sequence[str] | None = None,
        with_col_expr: str | collections.abc.Sequence[str] | None = None,
        key: str | None = None,
        subject_id_str: str | None = None,
        time: str | None = None,
        **kwargs: Any,
    ) -> pl.LazyFrame:
        """
        lazy-load the table `table`.parquet (or else `table`.csv), or take
        `frame` as already loaded, and perform some standard ETL tasks in the
        following order if specified:
        1. fix subject_id to `subject_id_str`
        2. perform a filter operation
        3. add columns
        4. perform an aggregation by `key` or self.cfg["subject_id"], over rows
           sorted on `time` if given, else in the table's order
        """
        if frame is not None:
            df = frame
        elif (f := self.raw_data_home / f"{table}.parquet").exists():
            df = pl.scan_parquet(f)
        elif (f := self.raw_data_home / f"{table}.csv").exists():
            df = pl.scan_csv(f)
        else:
            raise FileNotFoundError(
                f"No parquet / csv file found for {table=} in {self.raw_data_home}"
            )
        if subject_id_str is not None:
            df = df.with_columns(pl.col(subject_id_str).alias(self.cfg["subject_id"]))
        if filter_expr is not None:
            df = df.filter(
                self.slightly_safer_eval(filter_expr)
                if isinstance(filter_expr, str)
                else [self.slightly_safer_eval(c) for c in filter_expr]
            )
        if with_col_expr is not None:
            df = df.with_columns(
                self.slightly_safer_eval(with_col_expr)
                if isinstance(with_col_expr, str)
                else [self.slightly_safer_eval(c) for c in with_col_expr]
            )
        if agg_expr is not None:
            df = (
                (df.sort(time) if time is not None else df)
                .group_by(key if key is not None else self.cfg["subject_id"])
                .agg(
                    self.slightly_safer_eval(agg_expr)
                    if isinstance(agg_expr, str)
                    else [self.slightly_safer_eval(c) for c in agg_expr]
                )
            )
        return df

    def get_reference_frame(self) -> pl.LazyFrame:
        """create the static reference frame as configured"""
        cfg = self.cfg["reference"]
        if self.reference_frame is not None:  # pull from cache if available
            return self.reference_frame
        df = self.load_table(**cfg)
        for tkv in cfg.get("augmentation_tables", []):
            df = df.join(
                self.load_table(**tkv),
                on=tkv["key"],
                validate=tkv["validation"],
                how="left",
                maintain_order="left",
            )
        for col in (cfg["start_time"], cfg["end_time"]):
            df = self.parse_datetime(df, col)
            df = df.with_columns(self.to_default_tz(df, col).alias(col))
        self.reference_frame = df  # cache result
        return self.reference_frame

    def get_entry(
        self,
        table: str,
        time: str,
        code: str,
        *,
        prefix: str | None = None,
        numeric_value: str | None = None,
        text_value: str | None = None,
        filter_expr: str | collections.abc.Sequence[str] | None = None,
        with_col_expr: str | collections.abc.Sequence[str] | None = None,
        reference_key: str | None = None,
        subject_id_str: str | None = None,
        fix_date_to_time: bool | None = None,
        agg_expr: str | collections.abc.Sequence[str] | None = None,
        key: str | None = None,
    ) -> pl.LazyFrame:
        """
        collate one configured entry into rows of
        subject_id, time, code, numeric_value, and text_value
        """
        df = self.load_table(
            table=table,
            # a REFERENCE entry starts from the reference frame, then takes the
            # same options as an entry over any other table
            frame=self.get_reference_frame() if table == "REFERENCE" else None,
            time=time,
            filter_expr=filter_expr,
            with_col_expr=with_col_expr,
            subject_id_str=subject_id_str,
            agg_expr=agg_expr,
            key=key,
        )
        schema = df.collect_schema()
        if time in schema.names():
            df = self.parse_datetime(df, time)
            schema = df.collect_schema()
            if fix_date_to_time:
                # a date cast to a time lands at 00:00 in whatever zone it was
                # cast in: the zone a tz-aware column carries, or the wall clock
                # of a naive one, which to_default_tz localizes below. fixing it
                # there also keeps midnight off the wire, since 23:59:59 exists
                # in every zone but midnight need not (some spring forward at 00:00)
                t = (
                    pl.col(time)
                    if self.is_tz_aware(schema, time)
                    else pl.col(time).cast(pl.Datetime(time_unit=self.time_unit))
                )
                # 00:00 would place the event at the start of its day and leak
                # it early; the end of the day is the conservative reading
                df = df.with_columns(
                    pl.when(t.dt.time() == pl.time(0, 0, 0))
                    .then(t.dt.replace(hour=23, minute=59, second=59))
                    .otherwise(t)
                    .alias(time)
                )
            df = df.with_columns(self.to_default_tz(df, time).alias(time))
        # otherwise `time` arrives normalized via the reference_key join below
        if reference_key is not None:
            # a bare Datetime drops the timezone, putting all three columns on
            # the same wall clock (and the same unit) for the comparison
            naive = pl.Datetime(time_unit=self.time_unit)
            df = df.join(
                self.get_reference_frame(), on=reference_key, how="inner"
            ).filter(
                pl.col(time)
                .cast(naive)
                .is_between(
                    pl.col(self.cfg["reference"]["start_time"]).cast(naive),
                    pl.col(self.cfg["reference"]["end_time"]).cast(naive),
                )
            )

        df = df.select(
            pl.col(self.cfg["subject_id"]).cast(pl.String).alias("subject_id"),
            # `time` was normalized to the default timezone when loaded above
            pl.col(time).alias("time"),
            pl.when(pl.col(code).is_not_null())
            .then(
                pl.concat_str(
                    [
                        pl.lit(prefix),
                        pl.col(code)
                        .cast(pl.String)
                        .str.to_lowercase()
                        .str.replace_all(r"\s+", "_")
                        .str.replace_all(",", "_")
                        .str.replace_all(r"_+", "_"),
                    ],
                    separator="//",
                    ignore_nulls=True,  # prefix is optional
                )
            )
            .alias("code"),
            (pl.col(numeric_value) if numeric_value else pl.lit(None))
            .cast(pl.Float32)  # dumb
            .alias("numeric_value"),
            (
                pl.col(text_value).str.to_lowercase().str.replace_all(r"\s+", "_")
                if text_value
                else pl.lit(None)
            )
            .cast(pl.String)
            .alias("text_value"),
        ).drop_nulls(subset=["subject_id", "time", "code"])

        if self.cfg.get("drop_duplicate_events", False):
            df = df.unique()

        return df

    def drop_events_outside_window(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        drop events more than `max_lookback_days` before their subject's
        start_time or more than `max_lookahead_days` after its end_time;
        a day is 24 hours of elapsed time, and an unset limit, a null bound,
        or a subject missing from the reference frame leaves that side open
        """
        lookback = self.cfg.get("max_lookback_days", None)
        lookahead = self.cfg.get("max_lookahead_days", None)
        if lookback is None and lookahead is None:
            return df
        keep = []
        if lookback is not None:
            earliest = pl.col("start_time") - pl.duration(
                days=lookback, time_unit=self.time_unit
            )
            keep.append((pl.col("time") >= earliest).fill_null(True))
        if lookahead is not None:
            latest = pl.col("end_time") + pl.duration(
                days=lookahead, time_unit=self.time_unit
            )
            keep.append((pl.col("time") <= latest).fill_null(True))
        bounds = self.get_reference_frame().select(
            pl.col(self.cfg["subject_id"]).cast(pl.String).alias("subject_id"),
            pl.col(self.cfg["reference"]["start_time"]).alias("start_time"),
            pl.col(self.cfg["reference"]["end_time"]).alias("end_time"),
        )
        return (
            df.join(
                bounds,
                on="subject_id",
                how="left",
                validate="m:1",
                maintain_order="left",
            )
            .filter(keep)
            .drop("start_time", "end_time")
        )

    def get_all(self) -> pl.LazyFrame:
        """
        concatenate every configured entry into one stream of events,
        dropping any outside the configured lookback and lookahead
        """
        return self.drop_events_outside_window(
            pl.concat(
                (self.get_entry(**entry) for entry in self.cfg.get("entries", []))
            )
        )

    def get_subject_splits(self) -> pl.DataFrame:
        """
        get the subject splits as configured: subjects, or with `group_id` their
        groups, are put in order and the order is cut at the configured fractions;
        `subject_splits.how` orders them by earliest start time (`time_based`, the
        default) or by the sha256 digest of each id (`uniformly_random`)
        """
        sid = self.cfg["subject_id"]
        # a null group_id, as `group_id:` reads once its value is commented out,
        # groups nothing, like a missing one
        group_id = self.cfg.get("group_id", None)
        key = group_id or sid
        order = (
            # distinct ids have unrelated digests, so their order is as good as a
            # uniform shuffle, but the same on every run and every machine, where
            # pl.Expr.hash could change it, and so the split, with polars' version
            pl.col(key)
            .cast(pl.String)
            .map_elements(
                lambda s: hashlib.sha256(s.encode()).hexdigest(), return_dtype=pl.String
            )
            if self.split_how == "uniformly_random"
            else pl.col("first_time")
        )
        partition = (
            self.get_reference_frame()
            .group_by(key)
            .agg(pl.col(self.cfg.reference.start_time).min().alias("first_time"))
            .sort(order, key)  # id breaks ties, so every run splits alike
            .with_row_index()
        ).collect()
        if self.split_how == "time_based" and (
            n := partition["first_time"].null_count()
        ):
            self.logger.warning(
                f"{n} of {partition.height} {'groups' if group_id else 'subjects'} "
                f"have no {self.cfg['reference']['start_time']}, so they sort "
                "first, and the configured fractions decide their splits"
            )
        # the fractions as written, exactly: in floating point, 0.7 + 0.1 is
        # 0.7999999999999999, which would cut 10 subjects at 7 and 7, not 7 and 8
        train, tuning = (
            fractions.Fraction(str(f))
            for f in (
                self.cfg.subject_splits.train_frac,
                self.cfg.subject_splits.tuning_frac,
            )
        )
        split_idx = [
            int(len(partition) * train),
            int(len(partition) * (train + tuning)),
        ]
        partition = partition.with_columns(
            split=pl.when(pl.col("index") < split_idx[0])
            .then(pl.lit(self.splits[0]))
            .when(pl.col("index") < split_idx[1])
            .then(pl.lit(self.splits[1]))
            .otherwise(pl.lit(self.splits[2]))
        )
        # a reference table may carry a split of its own, as a site's tables might;
        # dropped, or joining it to the groups' splits would keep it in their place
        ref = self.get_reference_frame().collect().drop("split", strict=False)
        if group_id:
            # each subject takes its group's split, and then joins the reference
            # table 1:1 as an ungrouped one does, so that a subject the table
            # lists twice fails here rather than being split twice
            partition = (
                ref.select(pl.col(sid), pl.col(group_id).alias("_group"))
                .join(
                    partition.select(pl.col(group_id).alias("_group"), "split"),
                    on="_group",
                    validate="m:1",
                )
                .drop("_group")
            )
        return partition.join(ref, on=sid, validate="1:1").select(
            # cast to match get_entry, so meds.parquet and subject_splits.parquet
            # share a key dtype and the downstream joins hold
            pl.col(self.cfg["subject_id"]).cast(pl.String).alias("subject_id"),
            "split",
            pl.col(self.cfg["reference"]["start_time"]).alias("start_time"),
            pl.col(self.cfg["reference"]["end_time"]).alias("end_time"),
        )

    def save_all(self, verbose: bool = False) -> None:
        """save collated data and subject splits to disc, optionally w/ summary stats"""
        meds_path = self.processed_data_home / "meds.parquet"
        meds_path.unlink(missing_ok=True)
        df_all = self.get_all()
        try:
            df_all.sink_parquet(meds_path, engine="streaming")
        except Exception as e:
            self.logger.warning(f"Streaming write failed: {e}")
            df_all.sink_parquet(meds_path, engine="in-memory", mkdir=True)
        df_splits = self.get_subject_splits()
        # null, as the key reads once every column under it is commented out,
        # passes nothing through, and a bare string names one column
        columns = self.cfg.get("pass_through_columns", None) or []
        if isinstance(columns, str):
            columns = [columns]
        if columns:
            df_splits = df_splits.join(
                self.reference_frame.select(
                    pl.col(self.cfg["subject_id"]).cast(pl.String).alias("subject_id"),
                    *columns,
                ).collect(),
                on="subject_id",
                how="inner",
                validate="1:1",
            )
        df_splits.write_parquet(
            self.processed_data_home / "subject_splits.parquet", mkdir=True
        )

        if verbose:
            self.logger.summarize_meds_like(df_all, df_splits)


if __name__ == "__main__":
    self = Collator(
        raw_data_home="./raw-data/raw-mimic/dev/",
        processed_data_home="./processed/mimic/",
    )
    self.save_all(verbose=True)
    print(self.get_subject_splits())
    # breakpoint()
