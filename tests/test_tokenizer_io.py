#!/usr/bin/env python3

"""tokenizer serialization, reload, transfer, and its small api surface"""

import collections
import datetime
import importlib.metadata as meta
import pathlib
import shutil
from collections.abc import Sequence

import polars as pl
import pytest
import synth
from conftest import Processed, copy_of, default_cfg, pad_vocabulary, plain
from omegaconf import OmegaConf
from omegaconf.errors import ReadonlyConfigError

from cocoa.collator import Collator
from cocoa.configurable import load_yaml
from cocoa.tokenizer import Tokenizer

YAML_KEYS = {
    "lookup",
    "counts",
    "bins",
    "is_training",
    "cfg",
    "created_dttm",
    "cocoa_version",
}

MIN_HOSP = [
    {
        "admission_dttm": datetime.datetime(2024, 1, 1, 0, 0),
        "discharge_dttm": datetime.datetime(2024, 1, 2, 0, 0),
    }
]

# one known code with a value away from every learned cut point, one unseen code
MIN_VITALS = [
    {"recorded_dttm": datetime.datetime(2024, 1, 1, 3, 0), "vital_value": 100.0},
    {
        "recorded_dttm": datetime.datetime(2024, 1, 1, 6, 0),
        "vital_category": "quokka vital",
        "vital_value": 100.0,
    },
]


def _seed(src: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    """copy collated artifacts out of one processed dir into another"""
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("meds.parquet", "subject_splits.parquet"):
        shutil.copy(pathlib.Path(src) / f, dest / f)
    return dest


def _by_time(path: pathlib.Path) -> pl.DataFrame:
    """tokenized timelines as (subject, timestamp) -> sorted tokens"""
    return (
        pl.read_parquet(path)
        .explode("tokens", "times", empty_as_null=False)
        .group_by("subject_id", "times")
        .agg(pl.col("tokens").sort())
        .sort("subject_id", "times")
    )


def _collate_minimal(runner, prefix: str = "VTL") -> pathlib.Path:
    """collate the hand-written one-subject dataset, optionally under a prefix"""
    raw = synth.write_minimal_dataset(
        runner.dir(), hospitalizations=MIN_HOSP, vitals=MIN_VITALS
    )
    cfg = synth.minimal_collation_cfg()
    cfg["entries"] = [{**cfg["entries"][0], "prefix": prefix}]
    dest = runner.dir()
    runner.collate(cfg=cfg, raw=raw, dest=dest)
    return dest


@pytest.fixture(scope="module")
def trained(tmp_path_factory, pipeline) -> Tokenizer:
    """a tokenizer learned once over the session collation, left in training mode"""
    dest = _seed(pipeline.path, tmp_path_factory.mktemp("learned"))
    tkzr = Tokenizer(processed_data_home=dest)
    tkzr.save_all()
    return tkzr


@pytest.fixture(scope="module")
def src_yaml(trained) -> pathlib.Path:
    """the tokenizer.yaml that transfer tests load from"""
    return trained.processed_data_home / "tokenizer.yaml"


@pytest.fixture(scope="module")
def src_vocab(src_yaml) -> dict:
    return dict(OmegaConf.load(src_yaml).lookup)


@pytest.fixture(scope="module")
def second(tmp_path_factory) -> Processed:
    """a second, independently generated dataset, collated with the defaults"""
    root = tmp_path_factory.mktemp("second")
    raw = synth.write_raw_dataset(root / "raw", n_patients=12)
    dest = root / "processed"
    dest.mkdir()
    Collator(raw_data_home=raw.root, processed_data_home=dest).save_all()
    return Processed(dest, raw)


# --- to_yaml / from_yaml -----------------------------------------------------


def test_to_yaml_from_yaml_preserves_artifacts_cfg_and_created_dttm(trained):
    cp = trained.from_yaml(trained.to_yaml())
    assert trained.lookup.height > 200 and trained.bins.height > 0
    assert cp.lookup.equals(trained.lookup)
    assert cp.bins.equals(trained.bins)
    assert cp.cfg == trained.cfg
    assert cp.created_dttm == trained.created_dttm
    assert len(cp) == len(trained)


def test_to_yaml_has_expected_top_level_keys_and_records_version(trained):
    y = OmegaConf.create(trained.to_yaml())
    assert set(y.keys()) == YAML_KEYS
    assert y.cocoa_version == meta.version("cocoa-tokenizer")
    assert y.created_dttm == trained.created_dttm
    assert dict(y.lookup) == dict(trained.lookup.select("to_tokenize", "token").rows())
    assert dict(y.counts) == dict(trained.lookup.select("to_tokenize", "count").rows())
    assert y.cfg.n_bins == trained.cfg.n_bins == 10


def test_from_yaml_tolerates_a_legacy_yaml_without_counts(trained):
    """tokenizers written before counts existed still load, with null counts"""
    y = OmegaConf.create(trained.to_yaml())
    del y.counts
    cp = trained.from_yaml(OmegaConf.to_yaml(y))
    assert cp.lookup.drop("count").equals(trained.lookup.drop("count"))
    assert cp.lookup["count"].null_count() == cp.lookup.height
    assert cp("EOS") == trained("EOS")


def test_from_yaml_keeps_the_fusion_a_tokenizer_was_trained_with(runner):
    """a config omitting `fused` fuses, and loading under an unfused one keeps that"""
    cfg = default_cfg("tokenization")
    del cfg["fused"]
    saved = Tokenizer(
        tokenization_cfg=runner.cfg_path("tokenization", cfg),
        processed_data_home=runner.dir(),
    ).to_yaml()
    assert OmegaConf.create(saved).cfg.fused is True
    unfused = {**default_cfg("tokenization"), "fused": False}
    loader = Tokenizer(
        tokenization_cfg=runner.cfg_path("tokenization", unfused),
        processed_data_home=runner.dir(),
    )
    loaded = loader.from_yaml(saved)
    assert loaded.cfg.fused is True and loaded.fused


def test_from_yaml_reads_a_legacy_yaml_without_fused_as_unfused(tmp_path):
    """yamls lacking `fused` predate recording it, and were tokenized unfused"""
    y = OmegaConf.create(Tokenizer(processed_data_home=tmp_path).to_yaml())
    del y.cfg.fused
    loader = Tokenizer(processed_data_home=tmp_path)
    assert loader.fused  # the shipped default fuses, yet the saved yaml wins
    loaded = loader.from_yaml(OmegaConf.to_yaml(y))
    assert loaded.cfg.fused is False and not loaded.fused


@pytest.mark.parametrize(
    "done_training,expected", [(True, False), (False, True)], ids=["frozen", "training"]
)
def test_from_yaml_freezes_unless_told_otherwise(trained, done_training, expected):
    """from_yaml lands in inference mode by default"""
    cp = trained.from_yaml(trained.to_yaml(), done_training=done_training)
    assert trained.is_training is True  # save_all does not freeze the learner
    assert cp.is_training is expected


def test_untrained_tokenizer_round_trips_with_null_artifacts(tmp_path):
    tkzr = Tokenizer(processed_data_home=tmp_path, n_bins=4)
    y = OmegaConf.create(tkzr.to_yaml())
    assert y.lookup is None and y.bins is None and y.cfg.n_bins == 4
    cp = tkzr.from_yaml(tkzr.to_yaml())
    assert cp.lookup is None and cp.bins is None
    assert len(cp) == 0
    assert cp.cfg.n_bins == 4


def test_from_yaml_prefers_saved_cfg_over_the_loading_config(runner, src_yaml):
    """the frozen tokenizer's own config wins over one passed at load time"""
    cfg = runner.cfg_path("tokenization", {**default_cfg("tokenization"), "n_bins": 4})
    loader = Tokenizer(tokenization_cfg=cfg, processed_data_home=runner.dir())
    assert loader.cfg.n_bins == 4
    loaded = loader.load(src_yaml)
    assert loaded.cfg.n_bins == 10
    assert loaded.bins.width == 10  # code + 9 breaks


def test_from_yaml_prefers_saved_cfg_over_command_line_overrides(runner, src_yaml):
    """overrides edit the loading config, so the saved config wins over them too"""
    loader = Tokenizer(processed_data_home=runner.dir(), overrides=["n_bins=4"])
    assert loader.cfg.n_bins == 4
    assert loader.load(src_yaml).cfg.n_bins == 10


def test_a_loaded_config_is_the_saved_one_alone(runner, src_yaml):
    """
    nothing of the loading config, its overrides or kwargs, or the shipped
    default is merged in, so a key the saved config lacks, as one from 26.6
    lacks shuffle_rows, stays absent and falls back as it did then
    """
    saved = OmegaConf.load(src_yaml)
    del saved.cfg.shuffle_rows
    old = runner.root / "tokenizer_26_6.yaml"
    old.write_text(OmegaConf.to_yaml(saved))
    cfg = {**default_cfg("tokenization"), "insert_clocks": True}
    loader = Tokenizer(
        tokenization_cfg=runner.cfg_path("tokenization", cfg),
        processed_data_home=runner.dir(),
        overrides=["shuffle_rows=true", "stray=1"],
        include_numeric_values=True,
    )
    assert loader.load(old).cfg == saved.cfg


def test_a_loaded_config_is_read_only(runner, src_yaml):
    loaded = Tokenizer(processed_data_home=runner.dir()).load(src_yaml)
    with pytest.raises(ReadonlyConfigError):
        loaded.cfg.n_bins = 4
    with pytest.raises(ReadonlyConfigError):
        loaded.cfg.spacers["1y+"] = 525960
    assert loaded.cfg.n_bins == 10 and "1y+" not in loaded.cfg.spacers


def test_saved_n_bins_drives_bins_reconstruction(runner):
    dest = runner.seed_collated()
    cfg = {**default_cfg("tokenization"), "n_bins": 4}
    tkzr = runner.tokenize(processed=dest, cfg=cfg)
    assert tkzr.bins.width == 4
    back = Tokenizer(processed_data_home=dest).load(dest / "tokenizer.yaml")
    assert back.cfg.n_bins == 4
    assert back.bins.columns == ["code", "break_1", "break_2", "break_3"]
    assert back.bins.equals(tkzr.bins)
    assert back.lookup.equals(tkzr.lookup)


def test_from_yaml_targets_the_loading_processed_dir(runner, src_yaml):
    dest = runner.dir()
    loaded = Tokenizer(processed_data_home=dest).load(src_yaml)
    assert loaded.processed_data_home == dest.resolve()


# --- save / load on disc -----------------------------------------------------


def test_save_creates_missing_parents_and_writes_to_yaml(trained, tmp_path):
    path = tmp_path / "no" / "such" / "dir" / "tokenizer.yaml"
    trained.save(path)
    assert path.exists()
    assert path.read_text() == trained.to_yaml()


def test_load_from_disc_round_trips(trained, tmp_path):
    path = tmp_path / "saved.yaml"
    trained.save(path)
    back = Tokenizer(processed_data_home=tmp_path).load(str(path))  # the cli passes str
    assert back.lookup.equals(trained.lookup)
    assert back.bins.equals(trained.bins)
    assert back.created_dttm == trained.created_dttm
    assert back.cfg == trained.cfg
    assert back.is_training is False


def test_load_reads_a_vocabulary_past_omegaconfs_yaml_node_limit(trained, tmp_path):
    path = tmp_path / "tokenizer.yaml"
    trained.save(path)
    back = Tokenizer(processed_data_home=tmp_path).load(pad_vocabulary(path))
    assert len(back) == len(trained) + 5_000
    assert back("PAD//4999") == len(trained) + 4_999


def test_save_all_writes_tokenizer_yaml_matching_the_vocabulary(trained, src_yaml):
    y = OmegaConf.load(src_yaml)
    assert set(y.keys()) == YAML_KEYS
    assert dict(y.lookup) == dict(trained.lookup.select("to_tokenize", "token").rows())
    assert y.lookup["UNK"] == 0
    assert y.is_training is True  # a freshly learned tokenizer is saved unfrozen
    assert len(dict(y.bins)) == trained.bins.height


def test_relearning_the_same_collation_gives_the_same_vocabulary(trained, pipeline):
    """vocabulary learning is deterministic across runs"""
    assert len(pipeline.vocab) > 0
    assert dict(trained.lookup.select("to_tokenize", "token").rows()) == pipeline.vocab


# --- dunders -----------------------------------------------------------------


@pytest.mark.parametrize("word", ["BOS", "EOS", "VTL//heart_rate_Q0", "SEX//female"])
def test_call_maps_known_word_to_its_token(trained, pipeline, word):
    assert word in pipeline.vocab  # expectation comes from the serialized vocab
    assert trained(word) == pipeline.vocab[word]
    assert word in trained


@pytest.mark.parametrize("word", ["#$%^&*()", "", "quokka", "VTL//heart_rate_Q42"])
def test_call_maps_unknown_word_to_zero(trained, pipeline, word):
    assert word not in pipeline.vocab
    assert trained(word) == 0
    assert word not in trained


def test_unk_is_token_zero_and_reads_as_absent(trained):
    """UNK occupies token 0, so __contains__ reports it as out-of-vocabulary"""
    assert trained("UNK") == 0
    assert "UNK" in trained.lookup["to_tokenize"].to_list()
    assert "UNK" not in trained


def test_len_equals_vocabulary_size(trained, src_vocab):
    assert len(trained) == trained.lookup.height == len(src_vocab)
    assert len(trained) > 200


def test_str_reports_size_and_mode(trained):
    frozen = trained.from_yaml(trained.to_yaml())
    assert f"of {len(trained)} words" in str(trained)
    assert "Tokenizer" in str(trained)
    assert "in training mode" in str(trained) and "(frozen)" not in str(trained)
    assert "(frozen)" in str(frozen) and "in training mode" not in str(frozen)


def test_repr_includes_created_dttm(trained):
    assert repr(trained).startswith(str(trained))
    assert trained.created_dttm in repr(trained)
    assert trained.created_dttm not in str(trained)


def test_fresh_tokenizer_is_empty(tmp_path):
    tkzr = Tokenizer(processed_data_home=tmp_path)
    assert len(tkzr) == 0
    assert tkzr("BOS") == 0
    assert "BOS" not in tkzr
    assert "of 0 words in training mode" in str(tkzr)


# --- frozen artifacts --------------------------------------------------------


@pytest.mark.parametrize(
    "method,msg",
    [
        ("get_bins", "Bins must be learned during training"),
        ("get_lookup", "Lookup table must be learned during training"),
    ],
)
def test_frozen_tokenizer_without_artifacts_refuses_to_learn(tmp_path, method, msg):
    tkzr = Tokenizer(processed_data_home=tmp_path, is_training=False)
    assert tkzr.bins is None and tkzr.lookup is None
    with pytest.raises(RuntimeError, match=msg):
        getattr(tkzr, method)(pl.LazyFrame())


@pytest.mark.parametrize("attr", ["bins", "lookup"])
def test_loaded_tokenizer_with_cleared_artifact_refuses_to_learn(
    trained, src_yaml, tmp_path, attr
):
    tkzr = Tokenizer(processed_data_home=tmp_path).load(src_yaml)
    assert getattr(tkzr, attr) is not None
    setattr(tkzr, attr, None)
    getter = {"bins": tkzr.get_bins, "lookup": tkzr.get_lookup}[attr]
    with pytest.raises(RuntimeError, match="must be learned during training"):
        getter(pl.LazyFrame())


def test_frozen_tokenizer_missing_bins_fails_save_all(runner, src_yaml):
    dest = runner.seed_collated()
    tkzr = Tokenizer(processed_data_home=dest).load(src_yaml)
    tkzr.bins = None
    with pytest.raises(RuntimeError, match="Bins must be learned during training"):
        tkzr.save_all()
    assert not (dest / "tokens_times.parquet").exists()


# --- tokenizer transfer ------------------------------------------------------


def test_transfer_reuses_the_source_vocabulary_and_bins(
    runner, second, trained, src_yaml
):
    """the transferred tokenizer is frozen, not relearned on the new dataset"""
    transferred = runner.tokenize(
        processed=_seed(second.path, runner.dir()), tokenizer_home=src_yaml
    )
    assert transferred.lookup.equals(trained.lookup)
    assert transferred.bins.equals(trained.bins)
    assert transferred.is_training is False

    # non-vacuity: the second dataset learns a different vocabulary on its own
    own = runner.tokenize(processed=_seed(second.path, runner.dir()))
    assert own.lookup.height > 100
    assert not own.lookup.equals(trained.lookup)
    assert not own.bins.equals(trained.bins)


def test_transfer_leaves_the_source_yaml_untouched(runner, second, src_yaml):
    before = src_yaml.read_text()
    runner.tokenize(processed=_seed(second.path, runner.dir()), tokenizer_home=src_yaml)
    assert src_yaml.read_text() == before


def test_transferred_yaml_is_frozen_and_keeps_source_provenance(
    runner, second, src_yaml, src_vocab
):
    dest = _seed(second.path, runner.dir())
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    y = OmegaConf.load(dest / "tokenizer.yaml")
    src = OmegaConf.load(src_yaml)
    assert dict(y.lookup) == src_vocab
    assert dict(y.bins) == dict(src.bins)
    assert y.is_training is False  # a transferred tokenizer records itself as frozen
    assert y.created_dttm == src.created_dttm
    assert y.cocoa_version == meta.version("cocoa-tokenizer")


def test_transferred_timelines_are_well_formed(runner, second, src_yaml, src_vocab):
    dest = _seed(second.path, runner.dir())
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    out = Processed(dest, second.manifest)
    subjects = sorted(second.manifest.subject_ids)
    assert out.tokens_times.height == len(subjects) > 0
    assert sorted(out.tokens_times["subject_id"].to_list()) == subjects
    for sid in subjects:
        line = out.timeline(sid)
        assert line[0] == "BOS" and line[-1] == "EOS"
        assert len(line) > 2
    every = out.tokens_times["tokens"].explode(empty_as_null=False)
    assert every.max() < len(src_vocab)


def test_transfer_unks_codes_absent_from_the_source_vocabulary(
    runner, second, src_yaml, src_vocab
):
    """
    synth plants two labs that never occur in a training split, so the source
    vocabulary cannot contain them; under transfer they must land on 0
    """
    unseen_codes = [
        "LAB-RES//" + lab.replace(" ", "_")
        for lab in (synth.TUNING_ONLY_LAB, synth.HELD_OUT_ONLY_LAB)
    ]
    assert not [w for w in src_vocab if w.startswith(tuple(unseen_codes))]

    dest = _seed(second.path, runner.dir())
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    events = pl.read_parquet(dest / "meds.parquet").filter(
        pl.col("code").is_in(unseen_codes)
    )
    assert events.height > 0
    flat = pl.read_parquet(dest / "tokens_times.parquet").explode(
        "tokens", "times", empty_as_null=False
    )
    for row in events.iter_rows(named=True):
        at = flat.filter(
            (pl.col("subject_id") == row["subject_id"])
            & (pl.col("times") == row["time"])
        )
        assert at.height > 0
        assert 0 in at["tokens"].to_list(), row


def test_transfer_maps_valueless_codes_to_their_source_tokens(
    runner, second, src_yaml, src_vocab
):
    """
    a code carrying neither a numeric nor a text value fuses to itself, so the
    source vocabulary alone determines its token in the new dataset
    """
    dest = _seed(second.path, runner.dir())
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    meds = pl.read_parquet(dest / "meds.parquet").filter(
        pl.col("numeric_value").is_null() & pl.col("text_value").is_null()
    )
    assert meds.height > 100

    got = {
        (r["subject_id"], r["times"]): collections.Counter(r["tokens"])
        for r in _by_time(dest / "tokens_times.parquet").iter_rows(named=True)
    }
    want = {}
    for r in meds.iter_rows(named=True):
        key = (r["subject_id"], r["time"])
        want.setdefault(key, collections.Counter())[src_vocab.get(r["code"], 0)] += 1

    assert len(want) > 50
    seen = set()
    for key, counts in want.items():
        assert key in got, key
        assert counts <= got[key], key  # BOS/EOS and valued codes may be extra
        seen |= set(counts)
    assert len(seen - {0}) > 20


def test_transfer_applies_source_bins_and_unks_the_unseen_code(runner, src_yaml):
    breaks = list(dict(OmegaConf.load(src_yaml).bins)["VTL//heart_rate"])
    assert len(breaks) == 9
    assert all(abs(b - 100.0) > 1.0 for b in breaks)  # 100 is not near a cut point
    expected = "VTL//heart_rate_Q{}".format(sum(1 for b in breaks if b <= 100.0))

    dest = _collate_minimal(runner)
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    out = Processed(dest, None)
    assert out.timeline("H0") == ["BOS", expected, "UNK", "EOS"]
    assert out.tokens_times["tokens"].item().to_list()[2] == 0


def test_without_transfer_the_minimal_dataset_learns_its_own_bins(runner):
    """the contrast case: one training value per code puts every cut point on it"""
    dest = _collate_minimal(runner)
    runner.tokenize(processed=dest)
    out = Processed(dest, None)
    assert out.timeline("H0") == [
        "BOS",
        "VTL//heart_rate_Q9",
        "VTL//quokka_vital_Q9",
        "EOS",
    ]


def test_unseen_prefix_tokenizes_to_unk_and_sorts_before_eos(runner, src_yaml):
    """a prefix missing from `ordering` sorts last, though still before EOS"""
    dest = _collate_minimal(runner, prefix="ZZZ")
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    out = Processed(dest, None)
    assert pl.read_parquet(dest / "meds.parquet")["code"].to_list() == [
        "ZZZ//heart_rate",
        "ZZZ//quokka_vital",
    ]
    assert out.timeline("H0") == ["BOS", "UNK", "UNK", "EOS"]


def test_transfer_is_idempotent(runner, second, src_yaml):
    first = _seed(second.path, runner.dir())
    again = _seed(second.path, runner.dir())
    chained = _seed(second.path, runner.dir())
    a = runner.tokenize(processed=first, tokenizer_home=src_yaml)
    b = runner.tokenize(processed=again, tokenizer_home=src_yaml)
    c = runner.tokenize(processed=chained, tokenizer_home=first / "tokenizer.yaml")
    assert a.lookup.equals(b.lookup) and a.lookup.equals(c.lookup)
    assert a.bins.equals(c.bins)
    assert (first / "tokenizer.yaml").read_text() == (
        chained / "tokenizer.yaml"
    ).read_text()
    left, right = (
        pl.read_parquet(d / "tokens_times.parquet").sort("subject_id")
        for d in (first, chained)
    )
    assert left["tokens"].list.len().sum() > 100
    assert left.equals(right)


def test_loaded_tokenizer_reproduces_the_original_tokens(runner, trained, src_yaml):
    """same collated data in, same tokens out"""
    dest = _seed(trained.processed_data_home, runner.dir())
    runner.tokenize(processed=dest, tokenizer_home=src_yaml)
    src = trained.processed_data_home / "tokens_times.parquet"
    original = pl.read_parquet(src).sort("subject_id")
    again = pl.read_parquet(dest / "tokens_times.parquet").sort("subject_id")
    assert original.height > 0
    assert original.equals(again)


# --- appending to a vocabulary -----------------------------------------------

MEDS_SCHEMA = {
    "subject_id": pl.String,
    "time": pl.Datetime("us", "UTC"),
    "code": pl.String,
    "numeric_value": pl.Float32,
    "text_value": pl.String,
}


def _train_on(runner, codes: list, held_out: Sequence = ()) -> pathlib.Path:
    """
    a collated dir whose subject in training, S0, has `codes`, and whose held-out
    subject, S1, has the events `held_out`, an hour apart, each event a code or
    a (code, numeric value) pair
    """
    dest = runner.dir()
    start = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
    events = [("S0", e) for e in codes] + [("S1", e) for e in held_out]
    pl.DataFrame(
        [
            (sid, start + datetime.timedelta(hours=h), *pair, None)
            for h, (sid, e) in enumerate(events)
            for pair in [e if isinstance(e, tuple) else (e, None)]
        ],
        schema=MEDS_SCHEMA,
        orient="row",
    ).write_parquet(dest / "meds.parquet")
    pl.DataFrame(
        {"subject_id": ["S0", "S1"], "split": ["train", "held_out"]}
    ).write_parquet(dest / "subject_splits.parquet")
    return dest


def _vocabulary(path: pathlib.Path, lookup) -> pathlib.Path:
    """a yaml holding a lookup alone, which is all that appending reads"""
    path.write_text(OmegaConf.to_yaml({"lookup": lookup}))
    return path


def test_appending_keeps_the_given_tokens_and_numbers_new_words_after_them(runner):
    """
    appended to {a: 1, b: 2} and learning [a, c, c, a], a tokenizer keeps a at 1
    and b, unseen, at 2, and numbers the new words, BOS, EOS, and c, after
    them alphabetically, with UNK still 0; a frozen copy reads it back whole
    """
    dest = _train_on(runner, ["a", "c", "c", "a"])
    base = _vocabulary(runner.root / "base.yaml", {"a": 1, "b": 2})
    before = base.read_text()
    tkzr = runner.tokenize(processed=dest, append_to_vocabulary=base)
    p = Processed(dest, None)
    assert p.vocab == {"UNK": 0, "a": 1, "b": 2, "BOS": 3, "EOS": 4, "c": 5}
    assert list(p.vocab.values()) == list(range(6))  # listed by token
    assert p.counts == {"UNK": None, "a": 2, "b": 0, "BOS": 1, "EOS": 1, "c": 2}
    assert p.tokens_times["tokens"].to_list() == [[3, 1, 5, 5, 1, 4]]
    assert tkzr.is_training and p.tokenizer_yaml.is_training
    assert base.read_text() == before
    frozen = Tokenizer(processed_data_home=dest).load(dest / "tokenizer.yaml")
    assert frozen.lookup.equals(tkzr.lookup)


def test_appending_to_part_of_a_vocabulary_keeps_its_numbering(runner, trained):
    """
    the words appended to keep their tokens, here numbered against the alphabet,
    and the words learned beside them follow alphabetically: on the data the
    source was learned from, the words, counts, bins, and timelines come out
    the same, only renumbered
    """
    words = sorted(w for w in trained.lookup["to_tokenize"] if w != "UNK")
    kept = words[::3]
    base = {w: i for i, w in enumerate(reversed(kept), start=1)}
    new = sorted(set(words) - set(kept))
    assert len(kept) > 30 and len(new) > 60
    dest = runner.seed_collated()
    tkzr = runner.tokenize(
        processed=dest,
        append_to_vocabulary=_vocabulary(runner.root / "base.yaml", base),
    )
    p = Processed(dest, runner.raw)
    assert p.vocab == {
        "UNK": 0,
        **base,
        **{w: len(base) + 1 + i for i, w in enumerate(new)},
    }
    assert p.counts == dict(trained.lookup.select("to_tokenize", "count").rows())
    assert tkzr.bins.equals(trained.bins)
    learned = Processed(trained.processed_data_home, runner.raw)
    for sid in runner.raw.subject_ids:
        assert p.timeline(sid) == learned.timeline(sid)


def test_appending_to_a_tokenizers_own_vocabulary_reproduces_it(runner, trained):
    """
    relearned on its own data and appended to the very tokenizer.yaml that it
    then overwrites, which is read before tokenizing starts, a tokenizer and
    its timelines come out unchanged
    """
    dest = copy_of(trained.processed_data_home, runner.dir())
    tkzr = runner.tokenize(processed=dest, append_to_vocabulary=dest / "tokenizer.yaml")
    assert tkzr.lookup.equals(trained.lookup)
    assert tkzr.bins.equals(trained.bins)
    assert pl.read_parquet(dest / "tokens_times.parquet").equals(
        pl.read_parquet(trained.processed_data_home / "tokens_times.parquet")
    )


def test_appending_keeps_a_given_word_however_scant(runner):
    """min_training_ct prunes only new words: a given one keeps its token"""
    dest = _train_on(runner, ["AAA//kept", "AAA//new", "AAA//new", "AAA//scant"])
    runner.tokenize(
        processed=dest,
        cfg={**default_cfg("tokenization"), "min_training_ct": 2},
        append_to_vocabulary=_vocabulary(runner.root / "b.yaml", {"AAA//kept": 1}),
    )
    p = Processed(dest, None)
    assert p.vocab == {"UNK": 0, "AAA//kept": 1, "AAA//new": 2, "BOS": 3, "EOS": 4}
    assert p.counts["AAA//kept"] == 1
    assert p.timeline("S0") == [
        "BOS",
        "AAA//kept",
        "AAA//new",
        "AAA//new",
        "UNK",
        "EOS",
    ]


def test_appending_without_training_timelines_keeps_the_given_words_alone(
    runner, capsys
):
    """
    with nothing in the training split to learn from, the words appended to
    keep their tokens and every other word is UNK, as tokenize warns
    """
    dest = _train_on(runner, [], held_out=["a", "c"])
    capsys.readouterr()
    runner.tokenize(
        processed=dest,
        append_to_vocabulary=_vocabulary(runner.root / "base.yaml", {"a": 1, "b": 2}),
    )
    p = Processed(dest, None)
    assert p.vocab == {"UNK": 0, "a": 1, "b": 2}
    assert p.timeline("S1") == ["UNK", "a", "UNK", "UNK"]
    assert (
        "The training split holds no timelines to learn words from: only the "
        "appended vocabulary's words have tokens" in plain(capsys.readouterr().out)
    )


@pytest.mark.parametrize(
    "base,words",
    [
        ({"VTL//x_Q0": 1, "VTL//x_Q7": 2}, ["UNK", "UNK"]),
        ({"VTL//x_Q0": 1, "VTL//x": 2}, ["VTL//x", "VTL//x"]),
    ],
    ids=["binned-words-alone", "bare-code-too"],
)
def test_appending_leaves_the_values_of_a_code_without_bins_here_unbinned(
    runner, base, words
):
    """
    a code that the training split never gives a value gets no bins, so its
    values elsewhere stay unbinned, however large: never its lowest bin, which
    a vocabulary appended to can hold, but its bare code, if that's a word
    """
    held_out = [("VTL//x", 999.0), ("VTL//x", -999.0)]
    dest = _train_on(runner, ["VTL//y"], held_out=held_out)
    runner.tokenize(
        processed=dest,
        append_to_vocabulary=_vocabulary(runner.root / "base.yaml", base),
    )
    p = Processed(dest, None)
    assert "VTL//x" not in dict(p.tokenizer_yaml.bins)
    assert p.timeline("S1") == ["BOS", *words, "EOS"]


def test_appending_learns_its_bins_under_its_own_config(
    runner, second, src_yaml, src_vocab
):
    """
    only the vocabulary carries over: bins are learned afresh on this training
    split, here under a config with fewer bins than the source's, while the
    source's words keep their tokens, even those of bins no longer made
    """
    cfg = {**default_cfg("tokenization"), "n_bins": 4}
    own = runner.tokenize(processed=_seed(second.path, runner.dir()), cfg=cfg)
    dest = _seed(second.path, runner.dir())
    tkzr = runner.tokenize(processed=dest, cfg=cfg, append_to_vocabulary=src_yaml)
    assert tkzr.cfg.n_bins == 4
    assert tkzr.bins.equals(own.bins)
    vocab = Processed(dest, second.manifest).vocab
    assert {w: vocab[w] for w in src_vocab} == src_vocab
    assert set(vocab) == set(src_vocab) | set(own.lookup["to_tokenize"])
    new = sorted(set(vocab) - set(src_vocab))
    assert [vocab[w] for w in new] == list(range(len(src_vocab), len(vocab)))
    assert any(w.endswith("_Q9") for w in src_vocab)
    assert not any(w.endswith("_Q9") for w in own.lookup["to_tokenize"])


def test_appending_reads_a_vocabulary_past_omegaconfs_yaml_node_limit(
    runner, src_yaml, src_vocab
):
    padded = runner.root / "padded.yaml"
    shutil.copy(src_yaml, padded)
    pad_vocabulary(padded)
    tkzr = runner.tokenize(
        processed=runner.seed_collated(), append_to_vocabulary=padded
    )
    vocab = dict(tkzr.lookup.select("to_tokenize", "token").rows())
    assert vocab == dict(load_yaml(padded).lookup)
    assert len(vocab) == len(src_vocab) + 5_000


@pytest.mark.parametrize(
    "lookup,msg",
    [
        (None, "has no vocabulary"),
        ({"UNK": 3, "a": 1}, "must give UNK token 0"),
        ({"a": 0, "b": 1}, "must give UNK token 0"),
        ({"a": 1, "b": 1}, "each word its own token"),
        ({"a": 1, "c": 3}, "number its words 0 to 2, without gaps"),
        ({"UNK": 0, "a": 2, "b": 3}, "number its words 0 to 2, without gaps"),
    ],
    ids=[
        "untrained",
        "unk-not-zero",
        "word-at-zero",
        "shared-token",
        "gap-between-words",
        "gap-after-unk",
    ],
)
def test_appending_refuses_a_vocabulary_it_cannot_keep(tmp_path, lookup, msg):
    """it says so on construction, before reading any data"""
    path = _vocabulary(tmp_path / "base.yaml", lookup)
    with pytest.raises(ValueError, match=msg):
        Tokenizer(processed_data_home=tmp_path, append_to_vocabulary=path)


# --- options under reuse -----------------------------------------------------


def test_a_reused_tokenizer_keeps_every_option_it_was_trained_with(runner):
    """
    the loading config is the shipped default, so an option lost on reload
    would tokenize differently from the run that learned the tokenizer; the
    shipped spacers stand in for custom ones, which reuse keeps too (below)
    """
    shipped = default_cfg("tokenization")
    cfg = {
        **shipped,
        "n_bins": 4,
        "fused": False,
        "include_numeric_values": True,
        "include_hours_to_end_time": True,
        "min_training_ct": 3,
        "shuffle_rows": True,
        "ordering": list(reversed(shipped["ordering"])),
        "insert_spacers": True,
        "insert_clocks": True,
        "clocks": ["02", "14"],
    }
    learned = runner.seed_collated()
    runner.tokenize(processed=learned, cfg=cfg)
    reused = _seed(learned, runner.dir())
    tkzr = runner.tokenize(processed=reused, tokenizer_home=learned / "tokenizer.yaml")
    assert tkzr.is_training is False
    vocab = set(tkzr.lookup["to_tokenize"])
    assert {w for w in vocab if w.startswith("CLCK//")} == {"CLCK//02", "CLCK//14"}
    assert "Q3" in vocab and "Q4" not in vocab

    want, got = (pl.read_parquet(d / "tokens_times.parquet") for d in (learned, reused))
    assert want.columns == [
        "subject_id",
        "tokens",
        "times",
        "numeric_values",
        "hours_to_end_time",
    ]
    assert got.equals(want)
    # and the tokenizer.yaml written under reuse records the config it ran with
    assert (
        OmegaConf.load(reused / "tokenizer.yaml").cfg
        == OmegaConf.load(learned / "tokenizer.yaml").cfg
    )


def test_a_tokenizer_yaml_written_before_26_9_1_retokenizes_as_its_writer_did(runner):
    """
    such a yaml has no counts, and records its config as written, which could
    leave out every key but n_bins and ordering, `fused` among them, which then
    meant unfused; reloaded under the shipped default, it makes the tokens it
    made then
    """
    shipped = default_cfg("tokenization")
    learned = runner.seed_collated()
    runner.tokenize(
        processed=learned,
        cfg={
            "n_bins": shipped["n_bins"],
            "ordering": shipped["ordering"],
            "fused": False,
        },
    )
    y = OmegaConf.load(learned / "tokenizer.yaml")
    del y.counts, y.cfg.fused
    assert sorted(y.cfg) == ["n_bins", "ordering"]
    legacy = runner.root / "legacy.yaml"
    legacy.write_text(OmegaConf.to_yaml(y))

    reused = _seed(learned, runner.dir())
    tkzr = runner.tokenize(processed=reused, tokenizer_home=legacy)
    assert not tkzr.fused
    want, got = (pl.read_parquet(d / "tokens_times.parquet") for d in (learned, reused))
    assert want.columns == ["subject_id", "tokens", "times"]
    assert got.equals(want)


def test_a_reused_tokenizer_keeps_its_own_spacers(runner):
    """
    reused under the shipped default, a tokenizer trained with spacers of its
    own buckets gaps by those alone, not merged with the default's, so it
    reproduces its tokens and records only its own spacers
    """
    own = {"short": 10, "long": 100}
    p = runner.minimal(
        hospitalizations=MIN_HOSP,
        vitals=[  # gaps of 50 and 130 minutes
            {"recorded_dttm": datetime.datetime(2024, 1, 1, h, m), "vital_value": v}
            for h, m, v in ((0, 0, 1.0), (0, 50, 2.0), (3, 0, 3.0))
        ],
        tokenization={
            **default_cfg("tokenization"),
            "insert_spacers": True,
            "spacers": own,
        },
    )
    learned = p.timeline("H0")
    assert [w for w in learned if w.startswith("TIME//")] == [
        "TIME//short",
        "TIME//long",
    ]
    dest = _seed(p.path, runner.dir())
    tkzr = runner.tokenize(processed=dest, tokenizer_home=p.path / "tokenizer.yaml")
    assert dict(tkzr.cfg.spacers) == own
    reused = Processed(dest, None)
    assert reused.timeline("H0") == learned
    assert dict(reused.tokenizer_yaml.cfg.spacers) == own


def test_a_tokenizer_learned_without_numeric_values_fails_on_reuse(runner):
    """
    BUG (current behaviour asserted): with no finite numeric value to learn
    from, the tokenizer saves `bins: {}`, which from_yaml rebuilds as a frame of
    null-typed columns, so binning any data with it, even the data it was
    learned on, fails polars' join on `code`
    """
    p = runner.minimal(
        hospitalizations=MIN_HOSP,
        vitals=[{"recorded_dttm": datetime.datetime(2024, 1, 1, h)} for h in (3, 6)],
    )
    assert p.timeline("H0") == ["BOS", "VTL//heart_rate", "VTL//heart_rate", "EOS"]
    assert dict(p.tokenizer_yaml.bins) == {}
    with pytest.raises(pl.exceptions.PolarsError):
        runner.tokenize(
            processed=_seed(p.path, runner.dir()),
            tokenizer_home=p.path / "tokenizer.yaml",
        )
