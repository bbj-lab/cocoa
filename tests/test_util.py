#!/usr/bin/env python3

"""combining processed directories with cocoa.util.combine_processed_data"""

import datetime
import pathlib
import shutil

import polars as pl
import pytest
import yaml
from conftest import default_cfg, pad_vocabulary, write_cfg
from omegaconf import OmegaConf

from cocoa.util import combine_processed_data, common_number_type

ARTIFACTS = ("meds.parquet", "subject_splits.parquet", "tokens_times.parquet")
OLD_DTTM = "2000-01-01T00:00:00-06:00"
NEWER_DTTM = "2001-01-01T00:00:00-06:00"


def copy_processed(src, dest, *, suffix: str | None = None) -> pathlib.Path:
    """copy a processed dir, optionally suffixing every subject_id"""
    src, dest = pathlib.Path(src), pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if suffix is not None and f.suffix == ".parquet":
            pl.read_parquet(f).with_columns(
                pl.col("subject_id") + suffix
            ).write_parquet(dest / f.name)
        else:
            shutil.copy(f, dest / f.name)
    return dest


def canon(df: pl.DataFrame) -> pl.DataFrame:
    """a row-order-independent view: sorted by every non-nested column"""
    by = [c for c, t in df.schema.items() if not isinstance(t, pl.List)]
    return df.sort(by, nulls_last=True, maintain_order=True)


def read(d, name: str) -> pl.DataFrame:
    return pl.read_parquet(pathlib.Path(d) / name)


def subjects(d, name: str = "subject_splits.parquet") -> set:
    return set(read(d, name)["subject_id"].to_list())


@pytest.fixture(scope="module")
def inputs(tmp_path_factory, pipeline) -> tuple:
    """two processed dirs with identical configs but disjoint subject ids"""
    root = tmp_path_factory.mktemp("inputs")
    return (
        copy_processed(pipeline.path, root / "a", suffix="__a"),
        copy_processed(pipeline.path, root / "b", suffix="__b"),
    )


def test_combine_sums_rows_and_unions_subjects(inputs, tmp_path):
    a, b = inputs
    assert not subjects(a) & subjects(b), "inputs must be disjoint to be countable"
    out = pathlib.Path(combine_processed_data([a, b], tmp_path / "out"))
    for name in ARTIFACTS:
        n_a, n_b = read(a, name).height, read(b, name).height
        assert n_a > 0 and n_b > 0
        assert read(out, name).height == n_a + n_b
    assert subjects(out) == subjects(a) | subjects(b)
    assert subjects(out, "tokens_times.parquet") == subjects(a) | subjects(b)
    # one timeline per subject survives the concatenation
    assert read(out, "tokens_times.parquet")["subject_id"].n_unique() == len(
        subjects(out)
    )


@pytest.mark.parametrize("name", (*ARTIFACTS, "held_out_for_inference.parquet"))
def test_combine_preserves_rows_verbatim(inputs, tmp_path, name):
    a, b = inputs
    out = pathlib.Path(combine_processed_data([a, b], tmp_path / "out"))
    want = pl.concat([read(a, name), read(b, name)])
    got = read(out, name)
    assert got.height == want.height > 0
    assert canon(got).equals(canon(want))


def test_combine_does_not_modify_its_inputs(inputs, tmp_path):
    a, b = inputs
    before = {f: f.read_bytes() for d in (a, b) for f in sorted(d.iterdir())}
    assert len(before) >= 8  # artifacts of both inputs, none of them empty
    combine_processed_data([a, b], tmp_path / "out")
    assert {f: f.read_bytes() for f in before} == before


def test_combine_accepts_string_paths(inputs, tmp_path):
    a, b = inputs
    dest = tmp_path / "out"
    combine_processed_data([str(a), str(b)], str(dest))
    assert read(dest, "meds.parquet").height == (
        read(a, "meds.parquet").height + read(b, "meds.parquet").height
    )


def test_three_inputs_sum_rows(inputs, tmp_path):
    a, b = inputs
    c = copy_processed(a, tmp_path / "c", suffix="__c")
    out = pathlib.Path(combine_processed_data([a, b, c], tmp_path / "out"))
    for name in ARTIFACTS:
        want = sum(read(d, name).height for d in (a, b, c))
        assert read(out, name).height == want > 0
    assert subjects(out) == subjects(a) | subjects(b) | subjects(c)
    assert len(subjects(out)) == 3 * len(subjects(a))


def test_single_input_reproduces_it(inputs, tmp_path):
    a, _ = inputs
    out = pathlib.Path(combine_processed_data([a], tmp_path / "solo"))
    assert {f.name for f in out.iterdir()} == {f.name for f in a.iterdir()}
    for name in (*ARTIFACTS, "held_out_for_inference.parquet"):
        want, got = read(a, name), read(out, name)
        assert got.height == want.height > 0
        assert canon(got).equals(canon(want))


def test_output_directory_created_and_str_returned(inputs, tmp_path):
    a, _ = inputs
    dest = tmp_path / "deep" / "nested" / "out"
    assert not dest.exists()
    got = combine_processed_data([a], dest)
    assert isinstance(got, str)
    assert pathlib.Path(got).is_dir()
    assert pathlib.Path(got).samefile(dest)
    assert read(dest, "meds.parquet").height == read(a, "meds.parquet").height


def test_tokenizer_yaml_matches_inputs_with_refreshed_created_dttm(inputs, tmp_path):
    a, b = inputs
    dirs = [
        copy_processed(d, tmp_path / n) for d, n in zip(inputs, ("a", "b"), strict=True)
    ]
    for d in dirs:  # plant an old timestamp so a refresh is detectable
        cfg = OmegaConf.load(d / "tokenizer.yaml")
        cfg.created_dttm = OLD_DTTM
        (d / "tokenizer.yaml").write_text(OmegaConf.to_yaml(cfg))
    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))

    assert {f.name for f in out.glob("*.yaml")} == {"tokenizer.yaml"}
    want, got = (OmegaConf.load(d / "tokenizer.yaml") for d in (dirs[0], out))
    assert got.created_dttm != OLD_DTTM
    refreshed = datetime.datetime.fromisoformat(got.created_dttm)
    assert refreshed.tzinfo is not None
    assert refreshed > datetime.datetime.fromisoformat(OLD_DTTM)
    del want.created_dttm
    del got.created_dttm
    assert OmegaConf.to_container(got) == OmegaConf.to_container(want)
    # the substantive content really is there to have been compared
    assert len(got.lookup) > 100 and got.cfg.n_bins == 10


def test_combines_vocabularies_past_omegaconfs_yaml_node_limit(inputs, tmp_path):
    dirs = [copy_processed(d, tmp_path / d.name) for d in inputs]
    for d in dirs:
        pad_vocabulary(d / "tokenizer.yaml")
    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    want, got = (
        yaml.safe_load((d / "tokenizer.yaml").read_text())["lookup"]
        for d in (dirs[0], out)
    )
    assert got == want and "PAD//4999" in got


def test_matching_configs_do_not_warn(inputs, tmp_path, capsys):
    a, b = inputs
    capsys.readouterr()
    combine_processed_data([a, b], tmp_path / "out")
    assert "Configuration mismatch" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "stamps",
    [(OLD_DTTM, NEWER_DTTM), (None, OLD_DTTM), (OLD_DTTM, None)],
    ids=["both-stamped", "first-unstamped", "later-unstamped"],
)
def test_configs_differing_only_in_created_dttm_match(tmp_path, capsys, stamps):
    """when a tokenizer.yaml was created, or whether it says, is no mismatch;
    the combined one records when it was combined"""
    dirs = []
    for name, stamp in zip(("a", "b"), stamps, strict=True):
        cfg = {"lookup": {"UNK": 0, "BOS": 1, "EOS": 2}, "cfg": {"n_bins": 10}}
        if stamp is not None:
            cfg["created_dttm"] = stamp
        dirs.append(tmp_path / name)  # holding just the yaml, all that's compared
        write_cfg(dirs[-1] / "tokenizer.yaml", cfg)
    capsys.readouterr()
    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    assert "Configuration mismatch" not in capsys.readouterr().out
    combined = OmegaConf.load(out / "tokenizer.yaml").created_dttm
    newest = datetime.datetime.fromisoformat(NEWER_DTTM)
    assert datetime.datetime.fromisoformat(combined) > newest


def test_mismatched_configs_warn_but_still_combine(runner, tmp_path, capsys):
    """different n_bins: a warning on stdout, and the parquets combine anyway"""
    a, b = runner.seed_collated(), runner.seed_collated()
    runner.tokenize(processed=a)
    cfg = default_cfg("tokenization")
    cfg["n_bins"] = 5
    runner.tokenize(cfg=cfg, processed=b)
    assert (
        OmegaConf.load(a / "tokenizer.yaml").cfg.n_bins
        != OmegaConf.load(b / "tokenizer.yaml").cfg.n_bins
    )
    n_a, n_b = (read(d, "tokens_times.parquet").height for d in (a, b))

    capsys.readouterr()  # drop the stage chatter
    out = pathlib.Path(combine_processed_data([a, b], tmp_path / "out"))
    printed = capsys.readouterr().out
    assert "Configuration mismatch" in printed
    assert "tokenizer.yaml" in printed
    assert "n_bins" in printed  # the deepdiff names the offending key
    assert read(out, "tokens_times.parquet").height == n_a + n_b > 0

    # actual behaviour: only the first input's tokenizer survives, so the
    # combined timelines are decoded against a vocabulary half of them
    # were not built with
    kept = OmegaConf.load(out / "tokenizer.yaml")
    del kept.created_dttm
    first = OmegaConf.load(a / "tokenizer.yaml")
    del first.created_dttm
    assert kept == first
    words_a = {v: k for k, v in dict(first.lookup).items()}
    words_b = {
        v: k for k, v in dict(OmegaConf.load(b / "tokenizer.yaml").lookup).items()
    }
    assert [i for i in words_a if i in words_b and words_a[i] != words_b[i]]


def test_split_tokens_times_files_are_excluded(inputs, tmp_path):
    dirs = [
        copy_processed(d, tmp_path / n) for d, n in zip(inputs, ("a", "b"), strict=True)
    ]
    for d in dirs:
        shutil.copy(d / "tokens_times.parquet", d / "train_tokens_times.parquet")
    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    assert not (out / "train_tokens_times.parquet").exists()
    assert read(out, "tokens_times.parquet").height == sum(
        read(d, "tokens_times.parquet").height for d in dirs
    )


def test_shuffle_is_deterministic(inputs, tmp_path):
    a, b = inputs
    o1 = pathlib.Path(combine_processed_data([a, b], tmp_path / "o1"))
    o2 = pathlib.Path(combine_processed_data([a, b], tmp_path / "o2"))
    for name in ARTIFACTS:
        f1, f2 = read(o1, name), read(o2, name)
        assert f1.height > 0
        assert f1.equals(f2)  # same rows in the same order
        assert (o1 / name).read_bytes() == (o2 / name).read_bytes()


def test_output_is_shuffled_not_concatenated(inputs, tmp_path):
    a, b = inputs
    out = pathlib.Path(combine_processed_data([a, b], tmp_path / "out"))
    got = read(out, "tokens_times.parquet")["subject_id"].to_list()
    want = (
        read(a, "tokens_times.parquet")["subject_id"].to_list()
        + read(b, "tokens_times.parquet")["subject_id"].to_list()
    )
    assert len(got) == len(want) > 2
    assert sorted(got) == sorted(want)
    assert got != want
    # and the two inputs are interleaved, not merely block-concatenated
    head = got[: len(got) // 2]
    assert any(s.endswith("__a") for s in head)
    assert any(s.endswith("__b") for s in head)


def test_missing_column_is_inserted_as_null(inputs, tmp_path):
    """an extra column in the first input becomes null for the others"""
    dirs = [
        copy_processed(d, tmp_path / n) for d, n in zip(inputs, ("a", "b"), strict=True)
    ]
    name = "held_out_for_inference.parquet"
    read(dirs[0], name).with_columns(pl.lit(True).alias("extra_flag")).write_parquet(
        dirs[0] / name
    )
    n_a, n_b = (read(d, name).height for d in dirs)
    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))

    got = read(out, name)
    assert got.height == n_a + n_b
    assert "extra_flag" in got.columns
    assert got["extra_flag"].null_count() == n_b > 0
    assert set(got.filter(pl.col("extra_flag"))["subject_id"]) == subjects(
        dirs[0], name
    )
    assert set(got.filter(pl.col("extra_flag").is_null())["subject_id"]) == subjects(
        dirs[1], name
    )


def test_extra_column_in_later_input_raises(inputs, tmp_path):
    """
    actual behaviour: missing_columns="insert" only fills columns absent from
    the *first* input, so the same two dirs combine in one order and fail in
    the other
    """
    dirs = [
        copy_processed(d, tmp_path / n) for d, n in zip(inputs, ("a", "b"), strict=True)
    ]
    name = "held_out_for_inference.parquet"
    read(dirs[1], name).with_columns(pl.lit(True).alias("extra_flag")).write_parquet(
        dirs[1] / name
    )
    with pytest.raises(pl.exceptions.SchemaError, match="extra column"):
        combine_processed_data(dirs, tmp_path / "out")


@pytest.mark.parametrize("legacy", ["first", "second"])
def test_legacy_int64_tokens_are_upcast(inputs, tmp_path, legacy):
    """tokenizers <= 26.4.0 wrote List(Int64) tokens; the fallback recasts them"""
    dirs = [
        copy_processed(d, tmp_path / n) for d, n in zip(inputs, ("a", "b"), strict=True)
    ]
    target = dirs[0 if legacy == "first" else 1]
    read(target, "tokens_times.parquet").with_columns(
        pl.col("tokens").cast(pl.List(pl.Int64))
    ).write_parquet(target / "tokens_times.parquet")
    assert read(target, "tokens_times.parquet").schema["tokens"] == pl.List(pl.Int64)
    with pytest.raises(pl.exceptions.SchemaError):  # the plain scan cannot do it
        pl.scan_parquet(
            [d / "tokens_times.parquet" for d in dirs], missing_columns="insert"
        ).collect()

    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    got = read(out, "tokens_times.parquet")
    assert got.schema["tokens"] == pl.List(pl.UInt32)
    a, b = inputs  # the untouched originals: values must round-trip
    want = pl.concat([read(a, "tokens_times.parquet"), read(b, "tokens_times.parquet")])
    assert got.height == want.height > 0
    assert canon(got).equals(canon(want))


HELD_OUT, AGE = "held_out_for_inference.parquet", "age_at_admission"
EXTREMES = {
    pl.Int8: (-(2**7), 2**7 - 1),
    pl.UInt8: (0, 2**8 - 1),
    pl.Int32: (-(2**31), 2**31 - 1),
    pl.UInt32: (0, 2**32 - 1),
    pl.Int64: (-(2**63), 2**63 - 1),
    pl.UInt64: (0, 2**64 - 1),
}


def with_ages(inputs, tmp_path, dtypes, leading=None) -> list[pathlib.Path]:
    """
    copies of the inputs whose held-out ages are stored at these dtypes: whole
    numbers where an integer, fractional (x.5) where a float, and all null where
    Null, with each copy's first ages replaced by its `leading` values
    """
    leading = leading or [()] * len(dtypes)
    dirs = []
    for i, (d, dtype, first) in enumerate(zip(inputs, dtypes, leading, strict=True)):
        dirs.append(copy_processed(d, tmp_path / f"in{i}"))
        df = read(d, HELD_OUT)
        ages = df[AGE].floor().cast(pl.Int64).to_list()
        if dtype == pl.Null:
            ages = [None] * len(ages)
        elif dtype.is_float():
            ages = [a + 0.5 for a in ages]
        ages = [*first, *ages[len(first) :]]
        df.with_columns(pl.Series(AGE, ages, dtype=dtype)).write_parquet(
            dirs[-1] / HELD_OUT
        )
    assert [read(d, HELD_OUT).schema[AGE] for d in dirs] == list(dtypes)
    return dirs


@pytest.mark.parametrize(
    "dtypes, common",
    [
        ({pl.Int8, pl.Float32}, pl.Float64),
        ({pl.UInt8, pl.UInt16}, pl.UInt16),
        ({pl.Int8, pl.UInt16}, pl.Int32),
        ({pl.Int64, pl.UInt32}, pl.Int64),
        ({pl.Int8, pl.UInt64}, None),
        ({pl.Int64, pl.Int128}, None),
        ({pl.Float64, pl.Int128}, pl.Float64),
        ({pl.Float64, pl.Decimal(10, 2)}, None),
        ({pl.Int64, pl.Decimal(10, 2)}, None),
    ],
)
def test_common_number_type_holds_every_value_of_each(dtypes, common):
    """the narrowest that does, or None where no 64-bit type does"""
    assert common_number_type(dtypes) == common


@pytest.mark.parametrize(
    "dtypes, common",
    [
        ((pl.Float64, pl.Int64), pl.Float64),
        ((pl.Int64, pl.Float64), pl.Float64),
        ((pl.Int64, pl.Int32), pl.Int64),
        ((pl.Int32, pl.Int64), pl.Int64),
        ((pl.UInt64, pl.UInt32), pl.UInt64),
        ((pl.UInt32, pl.UInt64), pl.UInt64),
        ((pl.UInt32, pl.Int32), pl.Int64),
        ((pl.Int8, pl.UInt8), pl.Int16),
    ],
    ids=[
        "float-first",
        "float-later",
        "narrower-later",
        "narrower-first",
        "unsigned-narrower-later",
        "unsigned-narrower-first",
        "unsigned-beside-signed",
        "signed-beside-unsigned",
    ],
)
def test_a_number_stored_at_different_types_combines_at_one_holding_both(
    inputs, tmp_path, dtypes, common
):
    """
    sites store age_at_admission differently: Int32 at one, Int64 at most, and
    the Float64 midpoint of an age group at another; whichever input comes
    first, the combined column takes a type holding every input's values, even
    each integer type's extremes (a UInt64's 2**64 - 1 among them), and every
    value survives
    """
    floats = any(t.is_float() for t in dtypes)
    leading = [() if floats else EXTREMES[t] for t in dtypes]
    dirs = with_ages(inputs, tmp_path, dtypes, leading)
    with pytest.raises(pl.exceptions.SchemaError):  # the plain scan cannot do it
        pl.scan_parquet(
            [d / HELD_OUT for d in dirs], missing_columns="insert"
        ).collect()

    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    got = read(out, HELD_OUT)
    assert got.schema[AGE] == common
    want = pl.concat(
        [read(d, HELD_OUT).with_columns(pl.col(AGE).cast(common)) for d in dirs]
    )
    assert got.height == want.height > 0
    assert canon(got).equals(canon(want))
    if floats:  # the float input's fractions survive
        assert (got[AGE] % 1 == 0.5).any()
    else:  # and so do the integer inputs' extremes
        assert set(got[AGE]) >= {v for t in dtypes for v in EXTREMES[t]}


@pytest.mark.parametrize(
    "dtypes", [(pl.UInt64, pl.Int64), (pl.Int32, pl.UInt64)], ids=["first", "later"]
)
def test_a_uint64_beside_a_signed_integer_cannot_combine(inputs, tmp_path, dtypes):
    """no 64-bit integer type holds both, so the scan refuses, as polars does"""
    dirs = with_ages(inputs, tmp_path, dtypes)
    with pytest.raises(pl.exceptions.SchemaError, match="data type mismatch"):
        combine_processed_data(dirs, tmp_path / "out")


def with_a_third(inputs, tmp_path) -> tuple:
    """the two inputs and a third, with subject ids distinct from both"""
    return (*inputs, copy_processed(inputs[0], tmp_path / "c", suffix="__c"))


@pytest.mark.parametrize(
    "dtypes, common",
    [
        ((pl.Float64, pl.Int64, pl.Null), pl.Float64),
        ((pl.Null, pl.Int64, pl.Float64), pl.Float64),
        ((pl.Int64, pl.Null, pl.Float64), pl.Float64),
        ((pl.Null, pl.Int64, pl.Int64), pl.Int64),
    ],
    ids=["null-last", "null-first", "null-between", "null-first-else-one-type"],
)
def test_an_input_storing_a_column_as_null_has_no_say_in_its_type(
    inputs, tmp_path, dtypes, common
):
    """
    an input whose ages are all null can store them as Null, which the others'
    types override wherever it comes, its rows staying null
    """
    dirs = with_ages(with_a_third(inputs, tmp_path), tmp_path, dtypes)
    with pytest.raises(pl.exceptions.SchemaError):  # the plain scan cannot do it
        pl.scan_parquet(
            [d / HELD_OUT for d in dirs], missing_columns="insert"
        ).collect()

    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    got = read(out, HELD_OUT)
    assert got.schema[AGE] == common
    want = pl.concat(
        [read(d, HELD_OUT).with_columns(pl.col(AGE).cast(common)) for d in dirs]
    )
    assert canon(got).equals(canon(want))
    nulls = sum(
        read(d, HELD_OUT).height
        for d, t in zip(dirs, dtypes, strict=True)
        if t == pl.Null
    )
    assert got[AGE].null_count() == nulls > 0


@pytest.mark.parametrize(
    "dtypes, big, exact",
    [
        ((pl.Float64, pl.Int64), 2**53, True),
        ((pl.Float64, pl.Int64), -(2**53), True),
        ((pl.Float64, pl.Int64), 2**53 + 1, False),
        ((pl.Float64, pl.Int64), -(2**53) - 1, False),
        ((pl.Float64, pl.UInt64), 2**63, False),
        ((pl.Float64, pl.Int128), 2**53, True),
        ((pl.Float64, pl.Int128), 2**53 + 1, False),
        ((pl.Int128, pl.Float64), 2**53 + 1, False),
        ((pl.Float64, pl.Int64, pl.Null), 2**53 + 1, False),
    ],
    ids=[
        "2**53",
        "-2**53",
        "2**53+1",
        "-2**53-1",
        "uint64-2**63",
        "int128-2**53",
        "int128-2**53+1",
        "int128-first-2**53+1",
        "beside-null-2**53+1",
    ],
)
def test_an_integer_a_float_cannot_hold_exactly_is_refused(
    inputs, tmp_path, dtypes, big, exact
):
    """
    beside an input that stores it as a float, an integer column of any width is
    read as a Float64, which holds every integer exactly only within ±2**53; past
    that, combining raises rather than round the integer (2**53 + 1 would become
    2**53), a Null input beside them notwithstanding
    """
    sources = inputs if len(dtypes) == 2 else with_a_third(inputs, tmp_path)
    holder = next(i for i, t in enumerate(dtypes) if t.is_integer())
    leading = [(big,) if i == holder else () for i in range(len(dtypes))]
    dirs = with_ages(sources, tmp_path, dtypes, leading)
    if not exact:
        with pytest.raises(pl.exceptions.SchemaError, match=rf"{AGE}: .* {big}"):
            combine_processed_data(dirs, tmp_path / "out")
        return
    out = pathlib.Path(combine_processed_data(dirs, tmp_path / "out"))
    got = read(out, HELD_OUT)[AGE]
    assert got.dtype == pl.Float64
    assert int(float(big)) == big and float(big) in got.to_list()


def test_a_list_of_integers_beside_a_list_of_floats_cannot_combine(inputs, tmp_path):
    """
    only top-level numbers are read at a common type, and the scans cast only
    losslessly, so no integer in a list is rounded into a float
    """
    dirs = [copy_processed(d, tmp_path / n) for d, n in zip(inputs, "ab", strict=True)]
    for d, values in zip(dirs, ([0.5], [2**53 + 1]), strict=True):
        df = read(d, HELD_OUT)
        df.with_columns(pl.Series("values", [values] * df.height)).write_parquet(
            d / HELD_OUT
        )
    assert [read(d, HELD_OUT).schema["values"] for d in dirs] == [
        pl.List(pl.Float64),
        pl.List(pl.Int64),
    ]
    with pytest.raises(pl.exceptions.SchemaError, match="data type mismatch"):
        combine_processed_data(dirs, tmp_path / "out")


def test_parquet_only_in_later_input_is_ignored(inputs, tmp_path):
    a, b = inputs
    b2 = copy_processed(b, tmp_path / "b2")
    pl.DataFrame({"subject_id": ["x"], "junk": [1]}).write_parquet(
        b2 / "orphan.parquet"
    )
    out = pathlib.Path(combine_processed_data([a, b2], tmp_path / "out"))
    assert not (out / "orphan.parquet").exists()
    assert {f.name for f in out.iterdir()} == {f.name for f in a.iterdir()}


def test_parquet_missing_from_later_input_raises(inputs, tmp_path):
    a, b = inputs
    b2 = copy_processed(b, tmp_path / "b2")
    (b2 / "meds.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        combine_processed_data([a, b2], tmp_path / "out")


def test_timezone_mismatch_escapes_config_diff_and_raises(runner, tmp_path, capsys):
    """
    two dirs collated in different zones carry identical tokenizer.yamls, so
    the config diff says nothing and polars fails on the datetime columns after
    the yaml has already been written to the output
    """
    utc = runner.full()
    cfg = default_cfg("collation")
    cfg["default_timezone"] = "America/Chicago"
    chi = runner.full(collation=cfg)
    assert read(utc.path, "meds.parquet").schema["time"].time_zone == "UTC"
    assert read(chi.path, "meds.parquet").schema["time"].time_zone == "America/Chicago"
    left, right = (OmegaConf.load(d / "tokenizer.yaml") for d in (utc.path, chi.path))
    del left.created_dttm
    del right.created_dttm
    assert left == right, "the zone is not recorded in tokenizer.yaml"

    dest = tmp_path / "out"
    capsys.readouterr()
    with pytest.raises(
        pl.exceptions.SchemaError,
        match=r"data type mismatch for column \w+: incoming: .*America/Chicago",
    ):  # on whichever datetime column polars checks first
        combine_processed_data([utc.path, chi.path], dest)
    assert "Configuration mismatch" not in capsys.readouterr().out
    assert (dest / "tokenizer.yaml").exists()  # partial output is left behind
