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

# polars' integer types by width; a signed one holds an unsigned one only if wider
SIGNED = (pl.Int8, pl.Int16, pl.Int32, pl.Int64)
UNSIGNED = (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)


def common_number_type(
    dtypes: collections.abc.Collection[pl.DataType],
) -> pl.DataType | None:
    """
    the narrowest type that holds every value of each of these numeric types, or
    None if no 64-bit type does: Float64 if any is a float (though it holds an
    integer exactly only within ±2**53, which `combined_schema` checks), else an
    integer type as wide as the widest, signed if any is, and then wider than any
    unsigned one
    """
    if not all(t.is_float() or t in SIGNED or t in UNSIGNED for t in dtypes):
        return None  # a decimal, say, or a 128-bit integer
    if any(t.is_float() for t in dtypes):
        return pl.Float64()
    if all(t in UNSIGNED for t in dtypes):
        return max(dtypes, key=UNSIGNED.index)
    i = max(SIGNED.index(t) if t in SIGNED else UNSIGNED.index(t) + 1 for t in dtypes)
    return SIGNED[i]() if i < len(SIGNED) else None  # no Int64 holds a UInt64


def combined_schema(
    paths: collections.abc.Sequence[pathlib.Path],
) -> dict[str, pl.DataType]:
    """
    the first file's schema, but with each number the files store at different
    types read at one holding all their values (see `common_number_type`),
    whichever file comes first; raises a SchemaError rather than read into a
    Float64 an integer beyond ±2**53, past which it can't hold every integer
    """
    schemas = [pl.scan_parquet(p).collect_schema() for p in paths]
    schema = dict(schemas[0])
    for k in schema:
        dtypes = {s[k] for s in schemas if k in s}
        if len(dtypes) < 2 or not all(t.is_numeric() for t in dtypes):
            continue
        common = common_number_type(dtypes)
        if common is None:
            continue  # nothing holds them all, so the scan fails, as before
        schema[k] = common
        if not common.is_float():
            continue
        for p, s in zip(paths, schemas, strict=True):
            if k not in s or not s[k].is_integer():
                continue
            lo, hi = (
                pl.scan_parquet(p)
                .select(pl.col(k).min().alias("lo"), pl.col(k).max().alias("hi"))
                .collect()
                .row(0)
            )
            if any(v is not None and abs(v) > 2**53 for v in (lo, hi)):
                raise pl.exceptions.SchemaError(
                    f"can't combine column {k}: {p} holds integers from {lo} to"
                    f" {hi}, but another file stores it as a float, and a Float64"
                    " holds every integer exactly only within ±2**53"
                )
    return schema


def combine_processed_data(
    processed_data_homes: collections.abc.Iterable[pathlib.Path | str],
    processed_data_home: pathlib.Path | str,
) -> str:
    """
    combines processed data from multiple sources into a single new version:
    concatenates each parquet file of the first directory with its namesakes in
    the others, shuffling rows the same way every run and reading a number the
    inputs store at different types at one that holds all their values, and writes
    the first directory's tokenizer.yaml, warning where another's differs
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
            # Float64 midpoint of an age group at another)
            schema = combined_schema([d / f for d in input_dirs])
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
