#!/usr/bin/env python3

"""
tokenizes collated data into integer sequences, creating bins & a lookup table
"""

import datetime
import importlib.metadata as meta
import pathlib
import zoneinfo
from typing import Any

import polars as pl
from omegaconf import OmegaConf

from cocoa.configurable import Configurable, load_yaml, parse_yaml


class Tokenizer(Configurable):
    """
    converts collated data to tokenized timelines,
    learning bins and lookup table on training data;
    `save_all` writes tokens_times.parquet and tokenizer.yaml
    """

    default_file = "tokenization.yaml"

    def __init__(
        self,
        tokenization_cfg: pathlib.Path | str | None = None,
        *,
        processed_data_home: pathlib.Path | str,
        is_training: bool = True,
        append_to_vocabulary: pathlib.Path | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(tokenization_cfg, **kwargs)
        self.processed_data_home = (
            pathlib.Path(processed_data_home).expanduser().resolve()
        )

        self.bins: pl.DataFrame | None = None
        self.subject_splits: pl.LazyFrame | None = None
        self.lookup: pl.DataFrame | None = None
        # the vocabulary of the tokenizer.yaml appended to, whose words keep their
        # tokens in the lookup learned here
        self.base_lookup: pl.DataFrame | None = (
            self.read_lookup(append_to_vocabulary)
            if append_to_vocabulary is not None
            else None
        )
        self.is_training = is_training
        self.created_dttm = (
            datetime.datetime.now(zoneinfo.ZoneInfo("America/Chicago"))
            .replace(microsecond=0)
            .isoformat()
        )

    @property
    def fused(self) -> bool:
        """whether code, bin, and text value fuse into one word; fused if unset"""
        return bool(self.cfg.get("fused", True))

    def get_data(self) -> pl.LazyFrame:
        """lazily loads the collated events, and the subject splits alongside"""
        self.logger.info(f"Loading collated data with {self.processed_data_home=}")
        self.subject_splits = pl.scan_parquet(
            self.processed_data_home / "subject_splits.parquet"
        )  # allows processed_data_home to be set after initialization
        return pl.scan_parquet(self.processed_data_home / "meds.parquet")

    @staticmethod
    def add_ends(df: pl.LazyFrame) -> pl.LazyFrame:
        """add BOS / EOS codes at appropriate places"""
        return pl.concat(
            [
                df,
                df.group_by("subject_id")
                .agg(pl.col("time").min())
                .with_columns(code=pl.lit("BOS")),
                df.group_by("subject_id")
                .agg(pl.col("time").max())
                .with_columns(code=pl.lit("EOS")),
            ],
            how="diagonal",
        )

    def add_clocks(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """add clock codes if configured"""
        if self.cfg.get("insert_clocks", False):
            return pl.concat(
                [
                    df,
                    df.group_by("subject_id")
                    .agg(
                        start=pl.col("time").min().dt.truncate("1h"),
                        end=pl.col("time").max().dt.truncate("1h"),
                    )
                    .with_columns(
                        pl.datetime_ranges(
                            pl.col("start"),
                            pl.col("end"),
                            interval="1h",
                            closed="right",
                        )
                        .alias("time")
                        .list.filter(
                            pl.element().dt.strftime("%H").is_in(list(self.cfg.clocks))
                        )
                    )
                    .explode("time", keep_nulls=False, empty_as_null=False)
                    .drop_nulls(subset=["time"])
                    .with_columns(HH=pl.col("time").dt.strftime("%H"))
                    .select(
                        "subject_id",
                        "time",
                        pl.concat_str(pl.lit("CLCK//"), pl.col("HH")).alias("code"),
                    ),
                ],
                how="diagonal",
            )
        else:
            return df

    def get_bins(self, df: pl.LazyFrame) -> pl.DataFrame:
        """calculate bins for numeric values on training data"""
        if self.bins is None:
            if not self.is_training:
                raise RuntimeError("Bins must be learned during training")
            self.bins = (
                df.join(  # restrict to training data
                    self.subject_splits.filter(pl.col("split") == "train"),
                    on="subject_id",
                    validate="m:1",
                )
                .drop_nulls(subset=["numeric_value"])
                .drop_nans(subset=["numeric_value"])
                .group_by("code")
                .agg(
                    [
                        pl.col("numeric_value")
                        .quantile(i / self.cfg.n_bins)
                        .alias(f"break_{i}")
                        for i in range(1, self.cfg.n_bins)
                    ]
                )
                .sort("code")  # so tokenizer.yaml lists bins the same way every run
            ).collect()
        return self.bins

    def bin_data(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        discretize numeric values with learned cut points, leaving unbinned the
        values of a code without them, as one no training value had
        """
        return (
            df.join(self.get_bins(df).lazy(), on="code", how="left")
            .with_columns(
                pl.when(
                    pl.col("numeric_value").is_finite()
                    & pl.col("break_1").is_not_null()  # the code has cut points
                )
                .then(
                    pl.concat_str(
                        pl.lit("Q"),
                        pl.sum_horizontal(
                            [
                                pl.col(f"break_{i}") <= pl.col("numeric_value")
                                for i in range(1, self.cfg.n_bins)
                            ]
                        ).cast(pl.String),
                    )
                )
                .otherwise(None)
                .alias("binned_value")
            )
            .drop([f"break_{i}" for i in range(1, self.cfg.n_bins)])
        )

    def insert_time_spacers(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        add time spacing tokens if configured, one per gap between a subject's
        consecutive instants, as rows of their own at the later instant;
        this should be done after clock tokens are inserted
        """
        if self.cfg.get("insert_spacers", False):
            spcrs = dict(self.cfg.spacers)
            breaks = list(spcrs.values())[1:]
            if len(set(breaks)) < len(breaks):
                raise ValueError(f"spacer boundaries must be distinct: {spcrs}")
            # a gap takes the label listed in its bucket's place, so boundaries out
            # of ascending order would mislabel gaps; a frozen tokenizer goes on
            # labeling them as listed, as the releases that saved it unchecked did
            if self.is_training and list(spcrs.values()) != sorted(spcrs.values()):
                raise ValueError(
                    f"spacer boundaries must be in ascending order: {spcrs}"
                )
            return pl.concat(
                [
                    df,
                    df.select("subject_id", "time")
                    .unique()
                    .sort("subject_id", "time")
                    .with_columns(
                        tdiff_mins=(
                            pl.col("time") - pl.col("time").shift(1).over("subject_id")
                        ).dt.total_minutes()
                    )
                    .filter(pl.col("tdiff_mins") >= min(spcrs.values()))
                    .select(
                        "subject_id",
                        "time",
                        pl.concat_str(
                            pl.lit("TIME//"),
                            # the right-closed bin a gap falls in is the number of
                            # breaks it exceeds, in any order, as polars' `cut` had it
                            pl.sum_horizontal(
                                pl.lit(0, pl.UInt32),
                                *(pl.col("tdiff_mins") > b for b in breaks),
                            ).replace_strict(
                                dict(enumerate(spcrs)), return_dtype=pl.String
                            ),
                        ).alias("code"),
                    ),
                ],
                how="diagonal",
            )
        else:
            return df

    def get_pretokenized(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """prepare codes for tokenization, depending on whether fusion is configured"""
        return df.with_columns(
            (
                pl.concat_list(
                    pl.concat_str(
                        pl.col("code"),
                        pl.col("binned_value"),
                        pl.col("text_value"),
                        separator="_",
                        ignore_nulls=True,
                    )
                )
                if self.fused
                else pl.concat_list("code", "binned_value", "text_value")
            )
            .list.drop_nulls()
            .alias("to_tokenize")
        )

    def get_lookup(self, pt: pl.LazyFrame) -> pl.DataFrame:
        """
        create mapping from vocabulary to integer tokens on training data; the
        words of a vocabulary appended to keep their tokens, and words new to it
        take the tokens after its last
        """
        if self.lookup is None:
            if not self.is_training:
                raise RuntimeError("Lookup table must be learned during training")
            counts = (
                pt.join(  # restrict to training data
                    self.subject_splits.filter(pl.col("split") == "train"),
                    on="subject_id",
                    validate="m:1",
                )
                .explode("to_tokenize", empty_as_null=False)
                .group_by("to_tokenize")
                .len()
                .rename({"len": "count"})
                .collect()
            )
            if counts.is_empty():  # as when the training split is empty
                self.logger.warning(
                    "The training split holds no timelines to learn words from: "
                    + (
                        "only the appended vocabulary's words have tokens"
                        if self.base_lookup is not None
                        else "every word tokenizes as UNK (0)"
                    )
                )
            base = (
                self.base_lookup
                if self.base_lookup is not None
                else pl.DataFrame(
                    {"to_tokenize": ["UNK"], "token": [0]},
                    schema={"to_tokenize": pl.String, "token": pl.UInt32},
                )
            )  # UNK is 0
            new = counts.join(base, on="to_tokenize", how="anti")
            if (mn_ct := self.cfg.get("min_training_ct", -1) or 0) > 0:
                new = new.filter(
                    (pl.col("count") >= mn_ct)
                    | pl.col("to_tokenize").str.contains(
                        r"^(?:BOS$|EOS$|CLCK//|TIME//)"
                    )  # don't drop these even if scant
                )
            new = (
                new.sort("to_tokenize")  # tokens are assigned alphabetically
                .with_row_index("token", offset=base["token"].max() + 1)
                .select("to_tokenize", "token", "count")
            )
            kept = base.join(
                counts, on="to_tokenize", how="left", validate="1:1"
            ).with_columns(
                count=pl.when(pl.col("to_tokenize") != "UNK").then(
                    pl.col("count").fill_null(0)
                )
            )
            self.lookup = pl.concat([kept, new]).sort("token")
        return self.lookup

    @staticmethod
    def read_lookup(path: pathlib.Path | str) -> pl.DataFrame:
        """
        the vocabulary of the tokenizer.yaml at `path`, to append to: its lookup
        from words to tokens, with UNK as 0 whether listed or not; its tokens must
        run from 0 without a gap, as cotorra sizes a model by the number of words
        """
        data = load_yaml(pathlib.Path(path).expanduser().resolve())
        if data.get("lookup") is None:
            raise ValueError(f"{path} has no vocabulary (lookup) to append to")
        words = {"UNK": 0, **dict(data.lookup)}
        if words["UNK"] != 0 or len(set(words.values())) < len(words):
            raise ValueError(
                f"{path}'s lookup must give UNK token 0, and each word its own token"
            )
        if max(words.values()) != len(words) - 1:
            raise ValueError(
                f"{path}'s lookup must number its words 0 to {len(words) - 1}, "
                "without gaps"
            )
        return pl.DataFrame(
            {"to_tokenize": list(words), "token": list(words.values())},
            schema={"to_tokenize": pl.String, "token": pl.UInt32},
        )

    def get_priority(self) -> pl.DataFrame:
        """fetch ordering for sorting cotemporaneous codes"""
        # typed, so that an empty ordering, or a null one, as `ordering:` reads
        # once every prefix under it is commented out, still joins on code_type
        return (
            pl.Series("code_type", list(self.cfg.ordering or []), dtype=pl.String)
            .to_frame()
            .with_row_index("priority")
        )

    def tokenize_data(self, pt: pl.LazyFrame) -> pl.LazyFrame:
        """apply lookup table to pretokenized data"""
        priority = self.get_priority()
        n = priority.height
        t = (
            pt.with_columns(code_type=pl.col("code").str.split("//").list[0])
            .join(priority.lazy(), on="code_type", how="left", validate="m:1")
            .with_columns(
                priority=pl.when(pl.col("code") == "BOS")
                .then(-2)  # BOS opens the timeline, wherever ordering lists it
                .when(pl.col("code") == "EOS")
                .then(n + 1)  # EOS ends the timeline, after any prefix not in ordering
                .when(pl.col("priority").is_null() & (pl.col("code_type") == "TIME"))
                .then(-1)  # a spacer missing from ordering still opens its instant
                .otherwise(pl.col("priority").fill_null(n))
            )
            # thanks, @lukesolo-ml! numeric_value only breaks ties between otherwise
            # identical tokens, so that numeric_values is the same every run; and
            # subject_id orders the rows of subjects that open at the same instant
            .sort("time", "priority", "to_tokenize", "numeric_value", "subject_id")
            .explode("to_tokenize", empty_as_null=False)
            .join(
                self.get_lookup(pt).lazy(),
                on="to_tokenize",
                validate="m:1",
                how="left",
                maintain_order="left",  # the sort above is the timeline order
            )
            .with_columns(pl.col("token").fill_null(pl.lit(0, dtype=pl.UInt32)))
        )  # UNK is 0
        if self.cfg.get("include_hours_to_end_time", False):
            t = t.join(
                self.subject_splits.select("subject_id", "end_time"),
                on="subject_id",
                validate="m:1",
                how="left",
                maintain_order="left",
            ).with_columns(
                hours_to_end_time=(pl.col("end_time") - pl.col("time"))
                .dt.total_seconds()
                .truediv(3600)
            )
        return t.group_by("subject_id", maintain_order=True).agg(
            pl.col("token").alias("tokens"),
            pl.col("time").alias("times"),
            *(
                [pl.col("numeric_value").alias("numeric_values")]
                if self.cfg.get("include_numeric_values", False)
                else []
            ),
            *(
                [pl.col("hours_to_end_time")]
                if self.cfg.get("include_hours_to_end_time", False)
                else []
            ),
        )

    def shuffle_rows(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """shuffle the order of subjects' timelines if configured"""
        if self.cfg.get("shuffle_rows", False):
            return (
                df.with_row_index("_idx")
                .with_columns(pl.col("_idx").hash(seed=42))
                .sort("_idx")
                .drop("_idx")
            )
        return df

    def get_all(self, verbose: bool = False) -> pl.LazyFrame:
        """run all steps to convert collated data to tokenized timelines"""
        df = self.get_data()  # load data
        df = self.add_ends(df)  # add BOS/EOS tokens
        df = self.add_clocks(df)  # add clock tokens if configured
        df = self.bin_data(df)  # create bins from training data and bin numeric values
        df = self.insert_time_spacers(df)  # insert time spacer codes when configured
        df = self.get_pretokenized(df).cache()  # pretokenize
        df = self.tokenize_data(df)  # collect tokens into timelines
        df = self.shuffle_rows(df)  # shuffle the timelines if configured

        if verbose:
            self.logger.summarize_tokens_times(df, self.subject_splits, self.lookup)

        return df

    def save_all(self, verbose: bool = False) -> None:
        """
        get tokenized timelines and save them to disc,
        along with artifacts created during tokenization
        """
        df = self.get_all(verbose)
        df.sink_parquet(
            self.processed_data_home / "tokens_times.parquet", engine="streaming"
        )
        self.save(self.processed_data_home / "tokenizer.yaml")

    def __call__(self, word: str) -> int:
        """apply tokenizer to a single word"""
        try:
            return (
                self.lookup.filter(pl.col("to_tokenize") == word).select("token").item()
            )
        except (ValueError, AttributeError):
            return 0  # UNK

    def __contains__(self, word: str) -> bool:
        """is word in the tokenizer's vocabulary?"""
        return self.__call__(word) != 0

    def __str__(self) -> str:
        return "{sp} of {sz} words {md}".format(
            sp=self.__class__,
            sz=len(self),
            md="in training mode" if self.is_training else "(frozen)",
        )

    def __repr__(self) -> str:
        return str(self) + ", created {dttm}".format(dttm=self.created_dttm)

    def __len__(self) -> int:
        """number of tokens in vocabulary"""
        return len(self.lookup) if self.lookup is not None else 0

    def to_yaml(self) -> str:
        """yaml representation of tokenizer; sufficient for reconstruction"""
        return OmegaConf.to_yaml(
            {
                "lookup": dict(self.lookup.select("to_tokenize", "token").rows())
                if self.lookup is not None
                else None,
                "counts": dict(self.lookup.select("to_tokenize", "count").rows())
                if self.lookup is not None
                else None,
                "bins": {k: v for k, *v in self.bins.rows()}
                if self.bins is not None
                else None,
                "is_training": self.is_training,
                # resolved, so a reader need not know this version's fallback
                "cfg": {**OmegaConf.to_container(self.cfg), "fused": self.fused},
                "created_dttm": self.created_dttm,
                "cocoa_version": meta.version("cocoa-tokenizer"),
            }
        )

    def from_yaml(self, yaml_str: str, done_training: bool = True) -> "Tokenizer":
        """
        construct tokenizer from yaml representation, its config frozen as saved:
        read-only, and never merged with the shipped default, a passed config,
        overrides, or kwargs; places tokenizer into inference mode by default
        """
        data = parse_yaml(yaml_str)
        cfg = OmegaConf.to_container(data.cfg)
        # to_yaml records `fused`; a yaml without it predates that, when a config
        # omitting it tokenized unfused
        cfg.setdefault("fused", False)
        tkzr = self.__class__(
            processed_data_home=self.processed_data_home, is_training=data.is_training
        )
        tkzr.cfg = OmegaConf.create(cfg)
        OmegaConf.set_readonly(tkzr.cfg, True)
        tkzr.created_dttm = data.created_dttm
        if data.bins is not None:
            tkzr.bins = pl.DataFrame(
                [[k, *v] for k, v in dict(data.bins).items()],
                schema=["code", *[f"break_{i}" for i in range(1, cfg["n_bins"])]],
                orient="row",
            )
        if data.lookup is not None:
            counts = dict(data.get("counts") or {})
            tkzr.lookup = pl.DataFrame(
                [(w, t, counts.get(w)) for w, t in dict(data.lookup).items()],
                schema={
                    "to_tokenize": pl.String,
                    "token": pl.UInt32,
                    "count": pl.UInt32,
                },
                orient="row",
            )
        if done_training:
            tkzr.is_training = False
        return tkzr

    def save(self, path: pathlib.Path | str) -> None:
        """write yaml representation of tokenizer to disc"""
        to_file = pathlib.Path(path).expanduser().resolve()
        to_file.parent.mkdir(parents=True, exist_ok=True)
        with open(to_file, "w") as f:
            f.write(self.to_yaml())

    def load(self, path: pathlib.Path | str, done_training: bool = True) -> "Tokenizer":
        """retrieve tokenizer from saved yaml representation"""
        from_file = pathlib.Path(path).expanduser().resolve()
        with open(from_file, "r") as f:
            yaml_str = f.read()
        return self.from_yaml(yaml_str, done_training=done_training)


if __name__ == "__main__":
    self = Tokenizer(processed_data_home="./processed/mimic/")
    self.save_all(verbose=True)

    tkzr_cp = Tokenizer(processed_data_home="./processed/mimic/").from_yaml(
        self.to_yaml()
    )
    assert self.lookup.equals(tkzr_cp.lookup)
    assert self.bins.equals(tkzr_cp.bins)
    assert self("EOS") != 0
    assert "#$%^&*()" not in self

    # breakpoint()
