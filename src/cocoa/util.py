#!/usr/bin/env python3

"""
combine datasets processed with same configuration
"""

import collections.abc
import datetime
import pathlib
import zoneinfo

import polars as pl
from deepdiff import DeepDiff
from omegaconf import OmegaConf

from cocoa.configurable import load_yaml
from cocoa.logger import Logger


def combine_processed_data(
    processed_data_homes: collections.abc.Iterable[pathlib.Path | str],
    processed_data_home: pathlib.Path | str,
) -> str:
    """
    combines processed data from multiple sources into a single new version:
    concatenates each parquet file of the first directory with its namesakes in
    the others, shuffling rows the same way every run and reading a number the
    inputs store at different types at the widest of them, and writes the first
    directory's tokenizer.yaml, warning where another's differs
    """
    processed_data_home = pathlib.Path(processed_data_home).expanduser().resolve()
    processed_data_home.mkdir(parents=True, exist_ok=True)

    input_dirs = [pathlib.Path(p).expanduser().resolve() for p in processed_data_homes]
    parquets = [
        f.name
        for f in sorted(input_dirs[0].glob("*.parquet"))  # same order on any disk
        if "_tokens_times" not in f.name
    ]  # "{split}_tokens_times.parquet" files are recreated as needed
    yamls = [f.name for f in sorted(input_dirs[0].glob("*.yaml"))]

    for f in yamls:
        # configurations of combined data should match
        cfg0 = load_yaml(input_dirs[0] / f)
        if "created_dttm" in cfg0:
            del cfg0.created_dttm
        for d in input_dirs[1:]:
            cfg = load_yaml(d / f)
            if "created_dttm" in cfg:
                del cfg.created_dttm
            if cfg != cfg0:
                logger = Logger()
                logger.warning(
                    f"Configuration mismatch for {f} between {input_dirs[0]} and {d}"
                )
                logger.warning(
                    DeepDiff(
                        OmegaConf.to_container(cfg0, resolve=True),
                        OmegaConf.to_container(cfg, resolve=True),
                    )
                )
        cfg0.created_dttm = (
            datetime.datetime.now(zoneinfo.ZoneInfo("America/Chicago"))
            .replace(microsecond=0)
            .isoformat()
        )
        with open(processed_data_home / f, "w") as g:
            g.write(OmegaConf.to_yaml(cfg0))

    for f in parquets:
        try:
            (
                pl.scan_parquet([d / f for d in input_dirs], missing_columns="insert")
                .with_row_index("_idx")  # deterministic shuffle
                .with_columns(pl.col("_idx").hash(seed=42))
                .sort("_idx")
                .drop("_idx")
                .sink_parquet(processed_data_home / f)
            )
        except pl.exceptions.SchemaError:
            # the inputs disagree on a column's type: versions <=26.4.0 of tokenizer
            # created Int64 tokens when loaded from json, and sites store a number
            # differently (age_at_admission is Int32 at one, Int64 at most, and the
            # Float64 midpoint of an age group at another), so a number the inputs
            # disagree on is read at the widest, whichever input comes first:
            # Float64 if any stores a float, else Int64
            schemas = [pl.scan_parquet(d / f).collect_schema() for d in input_dirs]
            schema = dict(schemas[0])
            for k in schema:
                dtypes = {s[k] for s in schemas if k in s}
                if len(dtypes) > 1 and all(t.is_numeric() for t in dtypes):
                    floats = any(t.is_float() for t in dtypes)
                    schema[k] = pl.Float64 if floats else pl.Int64
            tk_cols = [k for k in schema if "tokens" in k]
            for k in tk_cols:
                schema[k] = pl.List(pl.Int64)
            pl.scan_parquet(
                [d / f for d in input_dirs],
                schema=schema,
                cast_options=pl.ScanCastOptions(
                    integer_cast=["upcast", "allow-float"], float_cast="upcast"
                ),
                missing_columns="insert",
            ).with_columns(
                [pl.col(k).cast(pl.List(pl.UInt32)) for k in tk_cols]
            ).with_row_index("_idx").with_columns(
                pl.col("_idx").hash(seed=42).alias("_rand")  # deterministic shuffle
            ).sort("_rand").drop(["_rand", "_idx"]).sink_parquet(
                processed_data_home / f
            )
    return str(processed_data_home)
