#!/usr/bin/env python3

"""the typer cli: help, stage invocations, config overrides, verbose output"""

import collections
import errno
import importlib.metadata
import pathlib
import platform
import re
import shutil
import socket
import subprocess
import sys
import warnings

import omegaconf.errors as oc_errors
import polars as pl
import pytest
from conftest import default_cfg, plain, write_cfg
from omegaconf import OmegaConf
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

import cocoa.cli
import cocoa.visualizer
from cocoa.cli import STAGES, app, route_overrides

COMMANDS = (
    "collate",
    "tokenize",
    "winnow",
    "pipeline",
    "combine-datasets",
    "visualize",
    "get-demo",
)

ARTIFACTS = (
    "meds.parquet",
    "subject_splits.parquet",
    "tokens_times.parquet",
    "tokenizer.yaml",
    "train_for_inference.parquet",
    "tuning_for_inference.parquet",
    "held_out_for_inference.parquet",
)
TOKENIZED = ARTIFACTS[:4]

COCOA_EXE = pathlib.Path(sys.executable).parent / "cocoa"

CLI = CliRunner()

Run = collections.namedtuple("Run", "path result")


def run(*args):
    """invoke the cli in-process; exceptions are captured on the result"""
    return CLI.invoke(app, [str(a) for a in args])


def squashed(text: str) -> str:
    """text with all whitespace dropped: rich wraps long paths mid-token"""
    return re.sub(r"\s+", "", plain(text))


def prefixes(meds: pl.DataFrame) -> set:
    """the code prefixes present in a collated frame"""
    return set(meds["code"].str.split("//").list.first().to_list())


def quantile_indices(vocab) -> set:
    """the Q indices appearing in a fused vocabulary"""
    return {int(m.group(1)) for w in vocab if (m := re.search(r"_Q(\d+)$", w))}


def lookup_of(processed) -> dict:
    """the vocabulary recorded in a processed dir's tokenizer.yaml"""
    return dict(OmegaConf.load(pathlib.Path(processed) / "tokenizer.yaml").lookup)


def bins_of(processed) -> dict:
    """the bin break points recorded in a processed dir's tokenizer.yaml"""
    cfg = OmegaConf.load(pathlib.Path(processed) / "tokenizer.yaml").bins
    return {k: list(v) for k, v in dict(cfg).items()}


def undated(page: str) -> str:
    """a rendered page without the moment it was rendered, which it records"""
    page, n = re.subn(r'"generated":"[^"]*"', '"generated":""', page)
    assert n == 1, "the page should record when it was rendered"
    return page


def interrupt() -> None:
    """serve_forever, as Ctrl-C ends it"""
    raise KeyboardInterrupt


class FakeServer:
    """a stand-in for the page's http server: it never binds, and serving ends
    at once, with `stop`"""

    def __init__(self, page: str, server_port: int, stop) -> None:
        self.page, self.server_port, self.stop = page, server_port, stop
        self.closed = False

    def serve_forever(self) -> None:
        raise self.stop

    def server_close(self) -> None:
        self.closed = True


class Serving:
    """what `visualize` asks of its server and browser, both faked"""

    def __init__(self) -> None:
        self.asked: list[tuple[str, int]] = []  # (host, port) of every try
        self.refusals: list[OSError] = []  # raised, in turn, instead of serving
        self.stop = KeyboardInterrupt  # how serving ends
        self.servers: list[FakeServer] = []
        self.opened: list[str] = []  # urls opened in a browser

    def make_server(self, page: str, host: str, port: int) -> FakeServer:
        self.asked.append((host, port))
        if self.refusals:
            raise self.refusals.pop(0)
        # as binding port 0 has the os pick one
        self.servers.append(FakeServer(page, port or 49152, self.stop))
        return self.servers[-1]


@pytest.fixture(autouse=True)
def no_serving(monkeypatch):
    """a test that would serve a page or open a browser fails rather than block,
    unless it fakes them itself, as `serving` does"""

    def refuse(*args, **kwargs):
        raise AssertionError("tests mustn't serve pages or open browsers")

    monkeypatch.setattr(cocoa.cli, "make_server", refuse)
    monkeypatch.setattr(cocoa.cli.webbrowser, "open", refuse)


@pytest.fixture
def serving(monkeypatch) -> Serving:
    """`visualize`'s http server and web browser, faked"""
    fake = Serving()
    monkeypatch.setattr(cocoa.cli, "make_server", fake.make_server)
    monkeypatch.setattr(cocoa.cli.webbrowser, "open", fake.opened.append)
    return fake


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory, raw_data) -> Run:
    """one `cocoa pipeline` invocation, shared by tests that only read it"""
    dest = tmp_path_factory.mktemp("cli_pipeline")
    result = run("pipeline", "-r", raw_data.root, "-p", dest)
    assert result.exit_code == 0, result.output
    return Run(dest, result)


@pytest.fixture(scope="module")
def stages_run(tmp_path_factory, raw_data) -> pathlib.Path:
    """the same work as `pipeline_run`, done by three separate invocations"""
    dest = tmp_path_factory.mktemp("cli_stages")
    for args in (
        ("collate", "-r", raw_data.root, "-p", dest),
        ("tokenize", "-p", dest),
        ("winnow", "-p", dest),
    ):
        result = run(*args)
        assert result.exit_code == 0, result.output
    return dest


@pytest.fixture
def tokenized(tmp_path, pipeline_run) -> pathlib.Path:
    """a writable copy of the collated + tokenized artifacts, per test"""
    dest = tmp_path / "tokenized"
    dest.mkdir()
    for f in TOKENIZED:
        shutil.copy(pipeline_run.path / f, dest / f)
    return dest


def test_cli_version_matches_installed_package_metadata():
    assert cocoa.cli.__version__ == importlib.metadata.version("cocoa-tokenizer")
    # calver YY.M.patch
    assert re.fullmatch(r"\d{2}\.\d{1,2}\.\d+", cocoa.cli.__version__)


def test_version_flag_prints_what_a_bug_report_needs_and_exits():
    """cocoa's version first, then python's and each required dependency's, but
    none from the extras; the flag runs no command"""
    result = run("--version")
    assert result.exit_code == 0
    lines = plain(result.output).splitlines()
    assert lines[0].split() == ["cocoa", cocoa.cli.__version__]
    found = dict(line.split(maxsplit=1) for line in lines)
    assert found["python"] == platform.python_version()
    assert found["platform"] == platform.platform()
    assert found["polars"] == importlib.metadata.version("polars")
    assert "not installed" not in found.values()
    assert "pytest" not in found  # an optional dependency, of the test extra


def test_version_flag_lists_a_dependency_it_cant_find_as_not_installed(monkeypatch):
    """a required dependency missing from the environment, as in a broken
    install, is listed as not installed, and the others as before"""
    installed = importlib.metadata.version

    def version(name: str) -> str:
        if name == "polars":
            raise importlib.metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(cocoa.cli, "version", version)
    result = run("--version")
    assert result.exit_code == 0
    found = dict(line.split(maxsplit=1) for line in plain(result.output).splitlines())
    assert found["polars"] == "not installed"
    assert found["typer"] == installed("typer")
    assert found["cocoa"] == cocoa.cli.__version__


def test_cli_declares_its_options_without_deprecated_typer_arguments():
    """typer 0.27 deprecates `is_flag`, which a bool option named without a `/`
    never needed; reloading reruns only the cli's own declarations"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.reload(cocoa.cli)
    assert [str(w.message) for w in caught if w.category is DeprecationWarning] == []


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_top_level_help_lists_every_command_and_the_version(flag):
    result = run(flag)
    assert result.exit_code == 0
    out = squashed(result.output)
    for command in COMMANDS:
        assert command in out
    assert f"v{cocoa.cli.__version__}" in out
    assert "--version" in out


HELP_TEXT = {
    "collate": (
        (
            "Collate raw data",
            "denormalized",
            "--collation-config",
            "--raw-data-home",
            "Config overrides",
        ),
        ("--tokenizer-home", "--winnowing-config"),
    ),
    "tokenize": (
        (
            "Tokenize collated data",
            "vocabulary",
            "--tokenizer-home",
            "-t",
            "--append-to-vocabulary",
            "Config overrides",
        ),
        ("--raw-data-home", "--collation-config"),
    ),
    "winnow": (
        (
            "Winnow timelines",
            "--winnowing-config",
            "--processed-data-home",
            "--output-home",
            "Config overrides",
        ),
        ("--raw-data-home", "--tokenizer-home"),
    ),
    "pipeline": (
        (
            "collate, tokenize, & winnow",
            "--collation-config",
            "--tokenization-config",
            "--winnowing-config",
            "--raw-data-home",
            "Config overrides",
        ),
        ("--tokenizer-home", "--append-to-vocabulary"),
    ),
    "combine-datasets": (
        ("Combine multiple processed datasets", "--output-data-dir", "-o"),
        ("--processed-data-home", "--raw-data-home", "Config overrides"),
    ),
    "visualize": (
        (
            "Visualize a subject's timeline, or the vocabulary",
            "without one, draws the vocabulary",
            "binned code's training values",
            "as a static pdf with --export-pdf, or both",
            "--export-html",
            "--export-pdf",
            "Save a static pdf of the page",
            "--visualization-config",
            "--show-winnowing",
            "Config overrides",
        ),
        ("--raw-data-home", "--tokenizer-home"),
    ),
    "get-demo": (
        (
            "Write the MIMIC-IV demo's CLIF tables, from clifpy",
            "--raw-data-home",
            "--verbose",
            "demo extra",
        ),
        ("--processed-data-home", "Config overrides"),
    ),
}


@pytest.mark.parametrize("flag", ["-h", "--help"])
@pytest.mark.parametrize("command", COMMANDS)
def test_command_help_shows_its_own_options(command, flag):
    expected, unexpected = HELP_TEXT[command]
    result = run(command, flag)
    assert result.exit_code == 0
    out = squashed(result.output)
    assert squashed(f"Usage: cocoa {command}") in out
    for needle in expected:
        assert squashed(needle) in out, needle
    for needle in unexpected:
        assert squashed(needle) not in out, needle


def test_collate_writes_artifacts_and_prints_both_paths(runner):
    dest = runner.root / "not_yet_created"  # the cli should make it
    result = run("collate", "-r", runner.raw.root, "-p", dest)
    assert result.exit_code == 0, result.output
    assert (dest / "meds.parquet").exists()
    assert (dest / "subject_splits.parquet").exists()
    out = squashed(result.output)
    assert "meds.parquet" in out
    assert "subject_splits.parquet" in out
    meds = pl.read_parquet(dest / "meds.parquet")
    splits = pl.read_parquet(dest / "subject_splits.parquet")
    assert meds.height > 0
    assert set(meds["subject_id"].to_list()) == set(runner.raw.subject_ids)
    assert sorted(splits["subject_id"].to_list()) == sorted(runner.raw.subject_ids)


def test_tokenize_writes_artifacts_and_prints_the_vocabulary_size(runner):
    dest = runner.seed_collated()
    result = run("tokenize", "-p", dest)
    assert result.exit_code == 0, result.output
    assert (dest / "tokens_times.parquet").exists()
    assert (dest / "tokenizer.yaml").exists()
    vocab = lookup_of(dest)
    assert len(vocab) > 1
    out = squashed(result.output)
    assert "tokens_times.parquet" in out
    assert "tokenizer.yaml" in out
    assert squashed(f"Vocabulary size: {len(vocab)} tokens") in out
    tokens_times = pl.read_parquet(dest / "tokens_times.parquet")
    assert tokens_times.height == len(runner.raw.subject_ids)
    assert tokens_times["tokens"].explode(empty_as_null=False).max() < len(vocab)


def test_winnow_writes_one_file_per_configured_split_and_prints_paths(
    tokenized, raw_data
):
    splits = default_cfg("winnowing")["splits"]
    assert len(splits) == 3  # the shipped default prepares all three
    result = run("winnow", "-p", tokenized)
    assert result.exit_code == 0, result.output
    out = squashed(result.output)
    for split in splits:
        assert (tokenized / f"{split}_for_inference.parquet").exists()
        assert f"{split}_for_inference.parquet" in out
    held_out = pl.read_parquet(tokenized / "held_out_for_inference.parquet")
    assert held_out.height > 0
    assert set(held_out["subject_id"].to_list()) <= set(
        raw_data.subjects_in_split("held_out")
    )


@pytest.mark.parametrize("flag", ["-o", "--output-home"])
def test_winnow_output_home_writes_there_and_prints_those_paths(
    tmp_path, tokenized, pipeline_run, flag
):
    out = tmp_path / "winnowed" / "held_out_only"  # the cli should make it
    result = run("winnow", "-p", tokenized, flag, out, "splits=[held_out]")
    assert result.exit_code == 0, result.output
    assert not list(tokenized.glob("*_for_inference.parquet"))
    assert {p.name for p in out.iterdir()} == {
        *TOKENIZED,
        "held_out_for_inference.parquet",
    }
    assert squashed(f"{out.resolve()}/held_out_for_inference.parquet") in squashed(
        result.output
    )
    held_out = pl.read_parquet(out / "held_out_for_inference.parquet")
    assert_frame_equal(
        held_out, pl.read_parquet(pipeline_run.path / "held_out_for_inference.parquet")
    )
    # so the output dir can be viewed on its own, winnowing included
    page = tmp_path / "timeline.html"
    sid = held_out["subject_id"][0]
    result = run("visualize", sid, "-p", out, "--show-winnowing", "-e", page)
    assert result.exit_code == 0, result.output
    assert '"winnowed":{' in page.read_text()


def test_pipeline_produces_every_artifact(pipeline_run, raw_data):
    for f in ARTIFACTS:
        assert (pipeline_run.path / f).exists(), f
    out = squashed(pipeline_run.result.output)
    for stage in ("Collation completed", "Tokenization completed", "Winnowing"):
        assert squashed(stage) in out
    assert squashed("Pipeline completed") in out
    tokens_times = pl.read_parquet(pipeline_run.path / "tokens_times.parquet")
    assert set(tokens_times["subject_id"].to_list()) == set(raw_data.subject_ids)


def test_pipeline_matches_three_separate_invocations(pipeline_run, stages_run):
    one, three = pipeline_run.path, stages_run

    meds = [pl.read_parquet(d / "meds.parquet") for d in (one, three)]
    assert meds[0].height > 0
    assert_frame_equal(*(m.sort(m.columns) for m in meds))

    splits = [pl.read_parquet(d / "subject_splits.parquet") for d in (one, three)]
    assert splits[0].height > 0
    assert_frame_equal(*(s.sort("subject_id") for s in splits))

    assert lookup_of(one) == lookup_of(three)
    assert bins_of(one) == bins_of(three)

    tt = [
        pl.read_parquet(d / "tokens_times.parquet").sort("subject_id")
        for d in (one, three)
    ]
    assert tt[0].height > 0
    assert_frame_equal(*tt)

    for split in ("train", "tuning", "held_out"):
        inf = [
            pl.read_parquet(d / f"{split}_for_inference.parquet").sort("subject_id")
            for d in (one, three)
        ]
        assert inf[0].height > 0
        assert_frame_equal(*inf)


@pytest.mark.parametrize("flag", ["-c", "--collation-config"])
def test_collation_config_override_limits_the_collated_entries(runner, flag):
    cfg = default_cfg("collation")
    assert len(prefixes_wanted := {"SEX", "VTL"}) < len(
        {e["prefix"] for e in cfg["entries"]}
    )  # the default collates strictly more than we ask for below
    cfg["entries"] = [e for e in cfg["entries"] if e["prefix"] in prefixes_wanted]
    cfg_path = write_cfg(runner.root / "reduced_collation.yaml", cfg)
    dest = runner.dir()
    result = run("collate", flag, cfg_path, "-r", runner.raw.root, "-p", dest)
    assert result.exit_code == 0, result.output
    meds = pl.read_parquet(dest / "meds.parquet")
    assert prefixes(meds) == prefixes_wanted
    # one SEX event per subject, plus every vitals row carrying a time
    vitals = pl.read_parquet(runner.raw.root / "clif_vitals.parquet")
    assert (
        meds.height
        == len(runner.raw.subject_ids)
        + vitals.filter(pl.col("recorded_dttm").is_not_null()).height
    )


@pytest.mark.parametrize("flag", ["-c", "--tokenization-config"])
def test_tokenization_config_override_changes_the_number_of_bins(
    runner, tokenized, pipeline, flag
):
    assert max(quantile_indices(pipeline.vocab)) == 9  # default n_bins=10
    cfg = default_cfg("tokenization")
    cfg["n_bins"] = 4
    cfg_path = write_cfg(runner.root / "four_bins.yaml", cfg)
    result = run("tokenize", flag, cfg_path, "-p", tokenized)
    assert result.exit_code == 0, result.output
    bins = bins_of(tokenized)
    assert len(bins) > 0
    assert {len(breaks) for breaks in bins.values()} == {3}  # n_bins - 1
    assert max(quantile_indices(lookup_of(tokenized))) == 3


@pytest.mark.parametrize("flag", ["-c", "--winnowing-config"])
def test_winnowing_config_override_limits_the_prepared_splits(runner, tokenized, flag):
    cfg = default_cfg("winnowing")
    cfg["splits"] = ["held_out"]
    cfg_path = write_cfg(runner.root / "held_out_only.yaml", cfg)
    result = run("winnow", flag, cfg_path, "-p", tokenized)
    assert result.exit_code == 0, result.output
    assert (tokenized / "held_out_for_inference.parquet").exists()
    assert not (tokenized / "train_for_inference.parquet").exists()
    assert not (tokenized / "tuning_for_inference.parquet").exists()
    out = squashed(result.output)
    assert "held_out_for_inference.parquet" in out
    assert "train_for_inference.parquet" not in out
    assert "tuning_for_inference.parquet" not in out


def test_winnow_without_splits_prepares_and_prints_held_out_alone(tokenized):
    """a config lacking `splits` prepares held_out only, as every release has"""
    result = run("winnow", "-p", tokenized, "~splits")
    assert result.exit_code == 0, result.output
    assert [p.name for p in tokenized.glob("*_for_inference.parquet")] == [
        "held_out_for_inference.parquet"
    ]
    out = squashed(result.output)
    assert squashed(f"{tokenized.resolve()}/held_out_for_inference.parquet") in out
    assert "train_for_inference.parquet" not in out
    assert "tuning_for_inference.parquet" not in out


@pytest.mark.parametrize(
    "command,args",
    [
        ("collate", ("-r", ".", "-p", ".")),
        ("tokenize", ("-p", ".")),
        ("winnow", ("-p", ".")),
        ("visualize", ("someone", "-p", ".")),
    ],
)
def test_each_stage_hands_its_overrides_to_its_config(command, args):
    """an unreadable override fails as the config loads, before any data is read"""
    result = run(command, *args, "no_such_key")
    assert isinstance(result.exception, ValueError), result.output
    assert "no_such_key" in str(result.exception)


def test_tokenize_override_changes_the_number_of_bins(tokenized):
    result = run("tokenize", "-p", tokenized, "n_bins=4")
    assert result.exit_code == 0, result.output
    assert {len(breaks) for breaks in bins_of(tokenized).values()} == {3}
    assert max(quantile_indices(lookup_of(tokenized))) == 3


def test_pipeline_routes_each_override_to_its_stage(runner, raw_data):
    dest = runner.dir()
    result = run(
        "pipeline",
        "-r",
        raw_data.root,
        "-p",
        dest,
        "collation.subject_splits={train_frac: 0.5, tuning_frac: 0.25}",
        "tokenization.n_bins=5",
        "winnowing.splits=[held_out]",
    )
    assert result.exit_code == 0, result.output
    splits = pl.read_parquet(dest / "subject_splits.parquet")
    n = len(raw_data.patient_ids)
    train = {s for p in raw_data.patient_ids[: n // 2] for s in raw_data.subjects_of[p]}
    assert set(splits.filter(pl.col("split") == "train")["subject_id"]) == train
    assert {len(breaks) for breaks in bins_of(dest).values()} == {4}
    assert (dest / "held_out_for_inference.parquet").exists()
    assert not (dest / "train_for_inference.parquet").exists()


@pytest.mark.parametrize("override", ["n_bins=5", "tokenizer.n_bins=5", "~threshold"])
def test_pipeline_refuses_an_override_that_names_no_stage(runner, raw_data, override):
    dest = runner.dir()
    result = run("pipeline", "-r", raw_data.root, "-p", dest, override)
    assert result.exit_code == 2
    assert squashed("doesn't say which stage it's for") in squashed(result.output)
    assert not (dest / "meds.parquet").exists()


def test_pipeline_checks_every_stage_before_running_any(runner, raw_data):
    """an unreadable winnowing override mustn't wait for collation to surface"""
    dest = runner.dir()
    result = run("pipeline", "-r", raw_data.root, "-p", dest, "winnowing.splits")
    assert isinstance(result.exception, ValueError), result.output
    assert "splits" in str(result.exception)
    assert not (dest / "meds.parquet").exists()


def test_pipeline_resolves_every_stage_before_running_any(runner, raw_data):
    """nor an interpolation naming a key no stage has, which fails as it's resolved"""
    dest = runner.dir()
    result = run(
        "pipeline", "-r", raw_data.root, "-p", dest, "winnowing.splits=${nonesuch}"
    )
    assert isinstance(result.exception, oc_errors.InterpolationKeyError), result.output
    assert "nonesuch" in str(result.exception)
    assert not (dest / "meds.parquet").exists()


@pytest.mark.parametrize(
    "overrides, routed",
    [
        (None, {}),
        (
            [
                "tokenization.n_bins=5",
                "collation.subject_splits.train_frac=0.5",
                "tokenization.fused=false",
            ],
            {
                "collation": ["subject_splits.train_frac=0.5"],
                "tokenization": ["n_bins=5", "fused=false"],
            },
        ),
        (
            [
                "~winnowing.threshold.duration_s",
                "+winnowing.threshold.first_occurrence=XFR-IN//icu",
                "++tokenization.n_bins=5",
            ],
            {
                "winnowing": [
                    "~threshold.duration_s",
                    "+threshold.first_occurrence=XFR-IN//icu",
                ],
                "tokenization": ["++n_bins=5"],
            },
        ),
    ],
    ids=["none", "plain", "operators"],
)
def test_pipeline_routes_overrides_in_order_keeping_their_operators(overrides, routed):
    """a leading ~, +, or ++ comes before the stage's name, and stays on"""
    assert route_overrides(overrides) == {s: routed.get(s, []) for s in STAGES}


@pytest.mark.parametrize(
    "stage, key",
    [
        ("collation", "subject_splits"),
        ("tokenization", "n_bins"),
        ("winnowing", "splits"),
    ],
)
def test_pipeline_checks_overrides_against_the_configs_it_is_given(
    runner, raw_data, stage, key
):
    """a key the given config lacks can't be deleted, though the shipped default
    has it, and the pipeline says so before running a stage"""
    cfg = default_cfg(stage)
    del cfg[key]
    path = write_cfg(runner.root / f"{stage}.yaml", cfg)
    dest = runner.dir()
    result = run(
        "pipeline",
        f"--{stage}-config",
        path,
        "-r",
        raw_data.root,
        "-p",
        dest,
        f"~{stage}.{key}",
    )
    assert result.exit_code == 1, result.output
    assert squashed("Running full pipeline") not in squashed(result.output)
    assert not list(dest.iterdir())


def test_pipeline_honours_all_three_config_overrides(runner, raw_data):
    collation = default_cfg("collation")
    collation["subject_splits"] = {"train_frac": 0.5, "tuning_frac": 0.25}
    tokenization = default_cfg("tokenization")
    tokenization["n_bins"] = 5
    winnowing = default_cfg("winnowing")
    winnowing["splits"] = ["held_out"]
    paths = [
        write_cfg(runner.root / f"pipeline_{name}.yaml", cfg)
        for name, cfg in (
            ("collation", collation),
            ("tokenization", tokenization),
            ("winnowing", winnowing),
        )
    ]
    dest = runner.dir()
    result = run(
        "pipeline",
        "--collation-config",
        paths[0],
        "--tokenization-config",
        paths[1],
        "--winnowing-config",
        paths[2],
        "-r",
        raw_data.root,
        "-p",
        dest,
    )
    assert result.exit_code == 0, result.output

    # half the patients train, a quarter tuning, the rest held out, assigned
    # chronologically; counted here in subjects
    expected = collections.Counter()
    for i, patient in enumerate(raw_data.patient_ids):
        n = len(raw_data.patient_ids)
        split = "train" if i < n // 2 else "tuning" if i < 3 * n // 4 else "held_out"
        expected[split] += len(raw_data.subjects_of[patient])
    splits = pl.read_parquet(dest / "subject_splits.parquet")
    assert collections.Counter(splits["split"].to_list()) == expected

    assert max(quantile_indices(lookup_of(dest))) == 4  # n_bins=5
    assert (dest / "held_out_for_inference.parquet").exists()
    assert not (dest / "train_for_inference.parquet").exists()


@pytest.mark.parametrize("flag", ["-t", "--tokenizer-home"])
def test_tokenizer_home_reuses_the_learned_vocabulary(runner, pipeline_run, flag):
    """a transferred tokenizer keeps its frozen vocabulary on a new dataset"""
    cfg = default_cfg("collation")
    cfg["entries"] = [e for e in cfg["entries"] if e["prefix"] in {"SEX", "VTL", "AGE"}]
    cfg_path = write_cfg(runner.root / "subset_collation.yaml", cfg)
    subset = runner.dir()
    assert (
        run("collate", "-c", cfg_path, "-r", runner.raw.root, "-p", subset).exit_code
        == 0
    )
    transferred = runner.dir()
    for f in TOKENIZED[:2]:
        shutil.copy(subset / f, transferred / f)

    assert run("tokenize", "-p", subset).exit_code == 0  # learns its own vocabulary
    source = lookup_of(pipeline_run.path)
    assert 0 < len(lookup_of(subset)) < len(source)

    result = run(
        "tokenize", flag, pipeline_run.path / "tokenizer.yaml", "-p", transferred
    )
    assert result.exit_code == 0, result.output
    assert lookup_of(transferred) == source
    assert bins_of(transferred) == bins_of(pipeline_run.path)
    out = squashed(result.output)
    assert squashed("Using pretrained tokenizer") in out
    assert squashed(f"Vocabulary size: {len(source)} tokens") in out
    assert squashed("-c and overrides don't apply") not in out


@pytest.mark.parametrize("via", ["config", "overrides"])
def test_tokenizer_home_uses_the_saved_config_as_written(runner, pipeline_run, via):
    """a tokenizer.yaml from 26.6 records no include_hours_to_end_time, and
    neither -c nor the overrides fill it in, nor change what the yaml records,
    like n_bins: the saved config is frozen, as `tokenize` says"""
    old = OmegaConf.load(pipeline_run.path / "tokenizer.yaml")
    for key in ("min_training_ct", "include_hours_to_end_time", "shuffle_rows"):
        del old.cfg[key]  # each added to the shipped config since 26.6
    src = runner.root / "tokenizer_26_6.yaml"
    src.write_text(OmegaConf.to_yaml(old))
    if via == "config":
        cfg = default_cfg("tokenization")
        cfg.update(include_hours_to_end_time=True, n_bins=4)
        args = ("-c", write_cfg(runner.root / "asked.yaml", cfg))
    else:
        args = ("include_hours_to_end_time=true", "n_bins=4")
    dest = runner.seed_collated()
    result = run("tokenize", "-t", src, "-p", dest, *args)
    assert result.exit_code == 0, result.output
    assert squashed(
        "Its saved config is used as written, so -c and overrides don't apply."
    ) in squashed(result.output)
    assert (
        "hours_to_end_time"
        not in pl.read_parquet(dest / "tokens_times.parquet").columns
    )
    assert OmegaConf.load(dest / "tokenizer.yaml").cfg == old.cfg
    assert lookup_of(dest) == lookup_of(pipeline_run.path)
    assert bins_of(dest) == bins_of(pipeline_run.path)


def test_append_to_vocabulary_keeps_the_tokens_of_the_vocabulary_given(runner):
    """
    learned on the full collation, a tokenizer appended to a subset's
    vocabulary keeps every token of it, numbers its other words after them,
    and takes overrides as any learned tokenizer does
    """
    cfg = default_cfg("collation")
    cfg["entries"] = [e for e in cfg["entries"] if e["prefix"] in {"SEX", "VTL", "AGE"}]
    cfg_path = write_cfg(runner.root / "subset_collation.yaml", cfg)
    subset = runner.dir()
    assert (
        run("collate", "-c", cfg_path, "-r", runner.raw.root, "-p", subset).exit_code
        == 0
    )
    assert run("tokenize", "-p", subset).exit_code == 0
    base = lookup_of(subset)

    dest = runner.seed_collated()
    result = run(
        "tokenize",
        "-p",
        dest,
        "--append-to-vocabulary",
        subset / "tokenizer.yaml",
        "n_bins=5",
    )
    assert result.exit_code == 0, result.output
    vocab = lookup_of(dest)
    assert {w: vocab[w] for w in base} == base
    new = set(vocab) - set(base)
    assert len(new) > len(base) > 10
    assert sorted(vocab[w] for w in new) == list(range(len(base), len(vocab)))
    assert {len(breaks) for breaks in bins_of(dest).values()} == {4}  # n_bins=5
    out = squashed(result.output)
    assert squashed("Appending to the vocabulary of") in out
    assert squashed(f"Vocabulary size: {len(vocab)} tokens, {len(new)} new") in out


def test_append_to_vocabulary_refuses_a_tokenizer_home_too(runner, pipeline_run):
    dest = runner.seed_collated()
    src = pipeline_run.path / "tokenizer.yaml"
    result = run("tokenize", "-p", dest, "-t", src, "--append-to-vocabulary", src)
    assert result.exit_code == 2  # a usage error, before anything is read
    out = re.sub(r"[─-╿]", "", squashed(result.output))  # its box, too
    assert squashed("Invalid value for '--append-to-vocabulary'") in out
    assert squashed("--tokenizer-home reuses one instead") in out
    assert not (dest / "tokens_times.parquet").exists()


@pytest.mark.parametrize("flag", ["-o", "--output-data-dir"])
def test_combine_datasets_merges_two_processed_dirs(tmp_path, pipeline_run, flag):
    inputs = []
    for name in ("first", "second"):
        d = tmp_path / name
        shutil.copytree(pipeline_run.path, d)
        inputs.append(d)
    dest = tmp_path / "combined"
    result = run("combine-datasets", *inputs, flag, dest)
    assert result.exit_code == 0, result.output
    out = squashed(result.output)
    assert squashed("Combine completed") in out
    assert squashed("Output at:") in out
    assert "combined" in out
    for f in ARTIFACTS:
        assert (dest / f).exists(), f
    for f in ("meds.parquet", "tokens_times.parquet", "held_out_for_inference.parquet"):
        before = pl.read_parquet(pipeline_run.path / f)
        after = pl.read_parquet(dest / f)
        assert before.height > 0
        assert after.height == 2 * before.height
    subjects = pl.read_parquet(dest / "tokens_times.parquet")["subject_id"].to_list()
    assert collections.Counter(subjects) == {
        s: 2
        for s in pl.read_parquet(pipeline_run.path / "tokens_times.parquet")[
            "subject_id"
        ].to_list()
    }
    assert lookup_of(dest) == lookup_of(pipeline_run.path)


@pytest.mark.parametrize("flag", ["-v", "--verbose"])
def test_verbose_collate_reports_row_and_subject_counts(runner, flag):
    dest = runner.dir()
    result = run("collate", flag, "-r", runner.raw.root, "-p", dest)
    assert result.exit_code == 0, result.output
    meds = pl.read_parquet(dest / "meds.parquet")
    assert meds.height > 0
    out = squashed(result.output)
    assert squashed(f"total rows: {meds.height}") in out
    assert squashed(f"unique subjects: {len(runner.raw.subject_ids)}") in out
    assert squashed("subjects by split") in out
    assert squashed("rows by split") in out
    for split in ("train", "tuning", "held_out"):
        assert split in out


def test_quiet_collate_omits_the_summary_statistics(runner):
    dest = runner.dir()
    result = run("collate", "-r", runner.raw.root, "-p", dest)
    assert result.exit_code == 0, result.output
    out = squashed(result.output)
    assert squashed("total rows:") not in out
    assert squashed("subjects by split") not in out


def test_quiet_pipeline_omits_every_stage_s_summary_statistics(pipeline_run):
    out = squashed(pipeline_run.result.output)
    for said in ("unique subjects:", "timeline length stats", "Prepared split"):
        assert squashed(said) not in out, said


@pytest.mark.parametrize("flag", ["-v", "--verbose"])
def test_verbose_tokenize_reports_timeline_statistics(tokenized, flag):
    result = run("tokenize", flag, "-p", tokenized)
    assert result.exit_code == 0, result.output
    n_subjects = pl.read_parquet(tokenized / "tokens_times.parquet").height
    assert n_subjects > 0
    out = squashed(result.output)
    assert squashed(f"total rows: {n_subjects}") in out
    assert squashed("timeline length stats") in out
    assert squashed("timeline duration stats") in out
    assert squashed("split-level info") in out
    assert squashed("example timeline") in out


@pytest.mark.parametrize("flag", ["-v", "--verbose"])
def test_verbose_winnow_reports_outcome_rates_per_split(tokenized, flag):
    result = run("winnow", flag, "-p", tokenized)
    assert result.exit_code == 0, result.output
    out = squashed(result.output)
    for split in default_cfg("winnowing")["splits"]:
        assert squashed(f"Prepared split {split} for inference") in out
    for token in ("DSCG//expired", "RESP//imv", "XFR-IN//icu"):
        assert token in out
    assert "past" in out and "future" in out


@pytest.mark.parametrize("flag", ["-v", "--verbose"])
def test_verbose_pipeline_reports_statistics_for_every_stage(runner, flag):
    dest = runner.dir()
    result = run("pipeline", flag, "-r", runner.raw.root, "-p", dest)
    assert result.exit_code == 0, result.output
    out = squashed(result.output)
    assert squashed(f"unique subjects: {len(runner.raw.subject_ids)}") in out
    assert squashed("timeline length stats") in out
    assert squashed("Prepared split held_out for inference") in out


@pytest.mark.parametrize(
    "args,missing",
    [
        (("collate", "-r", "{raw}"), "--processed-data-home"),
        (("collate", "-p", "{out}"), "--raw-data-home"),
        (("tokenize",), "--processed-data-home"),
        (("winnow",), "--processed-data-home"),
        (("pipeline", "-r", "{raw}"), "--processed-data-home"),
        (("combine-datasets", "{out}"), "--output-data-dir"),
        (("get-demo",), "--raw-data-home"),
    ],
)
def test_missing_required_option_exits_nonzero(runner, args, missing):
    out_dir = runner.dir()
    result = run(*(a.format(raw=runner.raw.root, out=out_dir) for a in args))
    assert result.exit_code == 2
    assert squashed(f"Missing option '{missing}'") in squashed(result.output)
    assert not list(out_dir.iterdir())


def test_unknown_command_exits_nonzero():
    result = run("frobnicate")
    assert result.exit_code == 2
    assert squashed("No such command") in squashed(result.output)


def test_nonexistent_raw_data_home_surfaces_an_error(runner):
    dest = runner.dir()
    result = run("collate", "-r", runner.root / "no_such_raw_home", "-p", dest)
    assert result.exit_code == 1
    assert isinstance(result.exception, FileNotFoundError)
    assert "clif_hospitalization" in str(result.exception)
    assert not (dest / "meds.parquet").exists()


@pytest.mark.parametrize("command", ["tokenize", "winnow"])
def test_stage_without_its_inputs_surfaces_an_error(runner, command):
    dest = runner.dir()  # empty: nothing has been collated into it
    result = run(command, "-p", dest)
    assert result.exit_code == 1
    assert isinstance(result.exception, FileNotFoundError)
    assert not list(dest.iterdir())


@pytest.mark.parametrize(
    "argv",
    [
        [sys.executable, "-m", "cocoa.cli"],
        pytest.param(
            [str(COCOA_EXE)],
            marks=pytest.mark.skipif(
                not COCOA_EXE.exists(), reason="console script not installed"
            ),
        ),
    ],
    ids=["module", "console-script"],
)
def test_out_of_process_invocation_runs_the_pipeline(tmp_path, raw_data, argv):
    dest = tmp_path / "out_of_process"
    proc = subprocess.run(
        [*argv, "pipeline", "-r", str(raw_data.root), "-p", str(dest)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for f in ARTIFACTS:
        assert (dest / f).exists(), f
    assert squashed("Pipeline completed") in squashed(proc.stdout)
    tokens_times = pl.read_parquet(dest / "tokens_times.parquet")
    assert set(tokens_times["subject_id"].to_list()) == set(raw_data.subject_ids)


def test_visualize_exports_a_page_for_a_subject(pipeline, tmp_path):
    sid = pipeline.tokens_times["subject_id"][0]
    out = tmp_path / "page" / "timeline.html"
    result = run("visualize", sid, "-p", pipeline.path, "-e", out)
    assert result.exit_code == 0, result.output
    assert out.exists() and f"Subject {sid}" in out.read_text()
    assert "timeline.html" in squashed(result.output)


def test_visualize_exports_a_pdf_for_a_subject(pipeline, tmp_path):
    sid = pipeline.tokens_times["subject_id"][0]
    out = tmp_path / "page" / "timeline.pdf"
    result = run("visualize", sid, "-p", pipeline.path, "--export-pdf", out)
    assert result.exit_code == 0, result.output
    assert out.read_bytes().startswith(b"%PDF-")
    assert "timeline.pdf" in squashed(result.output)
    assert "Serving" not in plain(result.output)


def test_visualize_exports_html_and_pdf_together(pipeline, tmp_path):
    sid = pipeline.tokens_times["subject_id"][0]
    html, pdf = tmp_path / "t.html", tmp_path / "t.pdf"
    result = run("visualize", sid, "-p", pipeline.path, "-e", html, "--export-pdf", pdf)
    assert result.exit_code == 0, result.output
    assert f"Subject {sid}" in html.read_text()
    assert pdf.read_bytes().startswith(b"%PDF-")
    out = squashed(result.output)
    assert str(html.resolve()).replace(" ", "") in out
    assert str(pdf.resolve()).replace(" ", "") in out


@pytest.mark.parametrize(
    "unclaimed, said",
    [
        ((), None),
        (("VTL",), "1 code prefix without a configured lane: VTL."),
        (("SEX", "VTL"), "2 code prefixes without a configured lane: SEX, VTL."),
    ],
)
@pytest.mark.parametrize("drawing", ["timeline", "vocabulary"])
def test_visualize_names_the_prefixes_no_lane_claims(
    pipeline, tmp_path, unclaimed, said, drawing
):
    vocab = {w.partition("//")[0] for w in pipeline.vocab if "//" in w}
    assert set(unclaimed) < vocab
    lanes = [{"prefixes": sorted(vocab - set(unclaimed))}]
    path = write_cfg(tmp_path / "visualization.yaml", {"lanes": lanes})
    sid = pipeline.tokens_times["subject_id"][0]
    args = (sid,) if drawing == "timeline" else ()
    result = run(
        "visualize", *args, "-p", pipeline.path, "-c", path, "-e", tmp_path / "t.html"
    )
    assert result.exit_code == 0, result.output
    output = " ".join(plain(result.output).split())
    if said is None:
        assert "without a configured lane" not in output
    else:
        assert said in output


def test_visualize_shows_winnowing_only_when_asked(pipeline, tmp_path):
    sid = pipeline.inference()["subject_id"][0]
    for args, winnowed in (
        ((), '"winnowed":null'),
        (("--show-winnowing",), '"winnowed":{'),
        (("show_winnowing=true",), '"winnowed":{'),
    ):
        out = tmp_path / f"{'-'.join(args) or 'none'}.html"
        result = run("visualize", sid, "-p", pipeline.path, "-e", out, *args)
        assert result.exit_code == 0, result.output
        assert winnowed in out.read_text()


def test_visualize_an_unknown_subject_exits_nonzero(pipeline, tmp_path):
    result = run("visualize", "nobody", "-p", pipeline.path, "-e", tmp_path / "x.html")
    assert result.exit_code == 1
    assert "No timeline" in plain(result.output)


@pytest.mark.parametrize(
    "args, host, port",
    [
        ((), "127.0.0.1", 8765),
        (("--host", "localhost", "--port", "0", "--open"), "localhost", 0),
    ],
    ids=["defaults", "given"],
)
def test_visualize_serves_the_page_it_would_export_until_interrupted(
    pipeline, tmp_path, serving, args, host, port
):
    sid = pipeline.tokens_times["subject_id"][0]
    result = run("visualize", sid, "-p", pipeline.path, *args)
    assert result.exit_code == 0, result.output
    assert serving.asked == [(host, port)]
    [server] = serving.servers
    exported = tmp_path / "timeline.html"
    assert run("visualize", sid, "-p", pipeline.path, "-e", exported).exit_code == 0
    assert undated(server.page) == undated(exported.read_text())
    url = f"http://{host}:{server.server_port}/"  # the port bound, if 0 was asked
    out = squashed(result.output)
    assert squashed(f"Serving: {url}") in out
    assert serving.opened == ([url] if "--open" in args else [])
    assert server.closed
    assert squashed("Stopped serving.") in out


def test_visualize_without_a_subject_exports_the_vocabulary(pipeline, tmp_path):
    out = tmp_path / "page" / "vocabulary.html"
    result = run("visualize", "-p", pipeline.path, "-e", out)
    assert result.exit_code == 0, result.output
    assert (
        f"<title>Vocabulary · {pipeline.path.name} · cocoa</title>" in out.read_text()
    )
    said = squashed(result.output)
    assert squashed(f"Rendered the vocabulary of {len(pipeline.vocab):,} words") in said
    assert str(out.resolve()).replace(" ", "") in said
    assert "Serving" not in plain(result.output)


@pytest.mark.parametrize(
    "args, host, port",
    [
        ((), "127.0.0.1", 8765),
        (("--host", "localhost", "--port", "0", "--open"), "localhost", 0),
    ],
    ids=["defaults", "given"],
)
def test_visualize_without_a_subject_serves_the_vocabulary_until_interrupted(
    pipeline, tmp_path, serving, args, host, port
):
    result = run("visualize", "-p", pipeline.path, *args)
    assert result.exit_code == 0, result.output
    assert serving.asked == [(host, port)]
    [server] = serving.servers
    exported = tmp_path / "vocabulary.html"
    rerun = run("visualize", "-p", pipeline.path, "-e", exported)
    assert rerun.exit_code == 0, rerun.output
    assert undated(server.page) == undated(exported.read_text())
    url = f"http://{host}:{server.server_port}/"
    out = squashed(result.output)
    assert squashed(f"Serving: {url}") in out
    assert serving.opened == ([url] if "--open" in args else [])
    assert server.closed
    assert squashed("Stopped serving.") in out


def test_visualize_without_a_subject_exports_the_vocabulary_as_a_pdf(
    pipeline, tmp_path, serving
):
    out = tmp_path / "page" / "vocabulary.pdf"
    result = run("visualize", "-p", pipeline.path, "--export-pdf", out)
    assert result.exit_code == 0, result.output
    data = out.read_bytes()
    title = f"Vocabulary · {pipeline.path.name} · cocoa".encode("utf-16-be")
    assert data.startswith(b"%PDF-")
    assert b"/Title <FEFF" + title.hex().upper().encode() + b">" in data
    said = squashed(result.output)
    assert squashed(f"Rendered the vocabulary of {len(pipeline.vocab):,} words") in said
    assert str(out.resolve()).replace(" ", "") in said
    assert serving.asked == []


def test_visualize_without_a_subject_exports_html_and_pdf_together(
    pipeline, tmp_path, serving
):
    html, pdf = tmp_path / "v.html", tmp_path / "v.pdf"
    result = run("visualize", "-p", pipeline.path, "-e", html, "--export-pdf", pdf)
    assert result.exit_code == 0, result.output
    assert f"<title>Vocabulary \u00b7 {pipeline.path.name} \u00b7 cocoa</title>" in (
        html.read_text()
    )
    assert pdf.read_bytes().startswith(b"%PDF-")
    out = squashed(result.output)
    assert str(html.resolve()).replace(" ", "") in out
    assert str(pdf.resolve()).replace(" ", "") in out
    assert serving.asked == []


def test_visualize_without_a_subject_refuses_show_winnowing(
    pipeline, tmp_path, serving
):
    pdf = tmp_path / "t.pdf"
    result = run(
        "visualize", "-p", pipeline.path, "--show-winnowing", "--export-pdf", pdf
    )
    assert result.exit_code == 2  # a usage error, before anything is drawn
    out = re.sub(r"[\u2500-\u257f]", "", squashed(result.output))  # its box, too
    assert squashed("Invalid value for '--show-winnowing'") in out
    assert squashed("it's for a subject's timeline, so give a subject id") in out
    assert serving.asked == [] and not pdf.exists()


def test_visualize_reads_its_first_argument_as_a_subject_id_whatever_it_says(
    pipeline, serving
):
    """nothing is guessed from an argument's spelling, so an override needs a
    subject id before it, and the vocabulary takes its config from -c"""
    result = run("visualize", "-p", pipeline.path, "show_winnowing=true")
    assert result.exit_code == 1
    assert squashed("No timeline for subject_id='show_winnowing=true'") in squashed(
        result.output
    )
    assert serving.asked == []


def test_visualize_serves_on_a_free_port_when_the_given_one_is_taken(
    pipeline, monkeypatch
):
    asked, started = [], []

    def make_server(page, host, port):
        asked.append(port)
        server = cocoa.visualizer.make_server(page, host=host, port=port)
        server.serve_forever = interrupt
        started.append(server)
        return server

    monkeypatch.setattr(cocoa.cli, "make_server", make_server)
    sid = pipeline.tokens_times["subject_id"][0]
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        result = run("visualize", sid, "-p", pipeline.path, "--port", port)
    assert result.exit_code == 0, result.output
    assert asked == [port, 0]
    [server] = started
    assert server.server_port not in (0, port)
    out = squashed(result.output)
    assert squashed(f"Port {port} is in use; serving on a free one instead.") in out
    assert squashed(f"Serving: http://127.0.0.1:{server.server_port}/") in out
    assert server.socket.fileno() == -1  # closed once stopped


def test_visualize_reraises_any_other_failure_to_serve(pipeline, serving):
    """only a port in use earns a second try, on a free one"""
    serving.refusals.append(PermissionError(errno.EACCES, "Permission denied"))
    sid = pipeline.tokens_times["subject_id"][0]
    result = run("visualize", sid, "-p", pipeline.path, "--port", "80")
    assert isinstance(result.exception, OSError), result.output
    assert result.exception.errno == errno.EACCES
    assert serving.asked == [("127.0.0.1", 80)]
    assert "Serving" not in plain(result.output)


def test_visualize_closes_the_server_however_serving_ends(pipeline, serving):
    serving.stop = RuntimeError("serving failed")
    sid = pipeline.tokens_times["subject_id"][0]
    result = run("visualize", sid, "-p", pipeline.path)
    assert result.exception is serving.stop
    [server] = serving.servers
    assert server.closed
    assert "Stopped serving" not in plain(result.output)


def test_visualize_an_unknown_subject_serves_nothing_and_is_named_verbatim(
    pipeline, serving
):
    """the error is printed as is, though rich would take [nobody] for markup"""
    result = run("visualize", "[nobody]", "-p", pipeline.path)
    assert result.exit_code == 1
    assert squashed("No timeline for subject_id='[nobody]'") in squashed(result.output)
    assert serving.asked == []


@pytest.mark.parametrize(
    "argv, code, said",
    [(["-h"], 0, f"v{cocoa.cli.__version__}"), (["frobnicate"], 2, "No such command")],
    ids=["help", "unknown-command"],
)
def test_main_runs_the_cli_on_the_command_line_arguments(
    monkeypatch, capsys, argv, code, said
):
    """`main`, the `cocoa` console script, exits with the command's status"""
    monkeypatch.setattr(sys, "argv", ["cocoa", *argv])
    with pytest.raises(SystemExit) as exited:
        cocoa.cli.main()
    assert exited.value.code == code
    captured = capsys.readouterr()
    assert squashed(said) in squashed(captured.out + captured.err)
