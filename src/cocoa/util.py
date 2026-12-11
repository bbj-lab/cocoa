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
    None if none does: Float64 if any is a float and the rest are integers (though
    it holds an integer exactly only within ±2**53, which `scan_combined`
    checks), else an integer type as wide as the widest, signed if any is, and
    then wider than any unsigned one, of at most 64 bits
    """
    if not all(t.is_float() or t.is_integer() for t in dtypes):
        return None  # a decimal, say
    if any(t.is_float() for t in dtypes):
        return pl.Float64()
    if all(t in UNSIGNED for t in dtypes):
        return max(dtypes, key=UNSIGNED.index)
    if not all(t in SIGNED or t in UNSIGNED for t in dtypes):
        return None  # a 128-bit integer
    i = max(SIGNED.index(t) if t in SIGNED else UNSIGNED.index(t) + 1 for t in dtypes)
    return SIGNED[i]() if i < len(SIGNED) else None  # no Int64 holds a UInt64


def scan_combined(paths: collections.abc.Sequence[pathlib.Path]) -> pl.LazyFrame:
    """
    the files' rows, in order, as one frame at the first file's schema, but with a
    column a file stores as Null (all nulls) typed by the others, each number the
    files store at different types read at one that holds all their values (see
    `common_number_type`) whichever file comes first, and token lists as UInt32
    (versions <=26.4.0 of tokenizer created Int64 tokens when loaded from json).
    The scans cast only losslessly, raising a SchemaError where they can't; an
    integer column read as a float is instead cast after a check that its values
    lie within ±2**53, past which a Float64 can't hold every integer, and the
    check raises a SchemaError where they don't
    """
    schemas = [pl.scan_parquet(p).collect_schema() for p in paths]
    schema = dict(schemas[0])
    for k in schema:
        dtypes = {s[k] for s in schemas if k in s and s[k] != pl.Null}
        if len(dtypes) == 1 and schema[k] == pl.Null:
            (schema[k],) = dtypes
        elif len(dtypes) > 1 and all(t.is_numeric() for t in dtypes):
            common = common_number_type(dtypes)
            if common is not None:
                schema[k] = common
    tk_cols = [k for k in schema if "tokens" in k]
    schema.update({k: pl.List(pl.Int64) for k in tk_cols})

    frames = []
    for p, s in zip(paths, schemas, strict=True):
        as_float = [
            k
            for k, t in schema.items()
            if t.is_float() and k in s and s[k].is_integer()
        ]
        for k in as_float:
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
        frames.append(
            pl.scan_parquet(
                p,
                schema={**schema, **{k: s[k] for k in as_float}},
                cast_options=pl.ScanCastOptions(
                    integer_cast="upcast", float_cast="upcast"
                ),
                missing_columns="insert",
            ).with_columns(pl.col(k).cast(schema[k]) for k in as_float)
        )
    return pl.concat(frames).with_columns(
        pl.col(k).cast(pl.List(pl.UInt32)) for k in tk_cols
    )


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
            # the inputs disagree on a column's type: as Int64 or UInt32 tokens, or
            # as a number sites store differently (age_at_admission is Int32 at one,
            # Int64 at most, and the Float64 midpoint of an age group at another)
            scan_combined([d / f for d in input_dirs]).with_row_index(
                "_idx"
            ).with_columns(
                pl.col("_idx").hash(seed=42).alias("_rand")  # deterministic shuffle
            ).sort("_rand").drop(["_rand", "_idx"]).sink_parquet(
                processed_data_home / f
            )
    return str(processed_data_home)
