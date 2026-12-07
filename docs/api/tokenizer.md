---
description:
    Reference for Tokenizer, the second stage, which turns collated events into
    integer timelines, learning a vocabulary and numeric bins on the training
    split.
---

# Tokenizer

<!-- prettier-ignore-start -->
!!! example "`cocoa tokenize`"

    Runs the tokenizer from the command line, reading `meds.parquet` and
    `subject_splits.parquet` in the processed data directory `-p` and writing
    `tokens_times.parquet` and `tokenizer.yaml` there (see the
    [CLI reference](cli.md#cocoa-tokenize) for every option):

    ```sh
    cocoa tokenize -p processed/demo
    ```

    With `--tokenizer-home` (`-t`) pointing at a `tokenizer.yaml`, it applies
    that tokenizer instead of learning one (see
    [Reusing a trained tokenizer](#reusing-a-trained-tokenizer)).
<!-- prettier-ignore-end -->

The `Tokenizer` is the second stage of the pipeline. It takes the collated events
and turns them into per-subject **integer sequences** ("timelines"), learning a
vocabulary and numeric-binning scheme along the way. Its behavior is driven by a
tokenization config (`tokenization.yaml`).

Crucially, both the vocabulary and the numeric bins are learned **only on the
training split**, so no information leaks from tuning or held-out subjects.

## What it produces

Running the tokenizer (via [`save_all`][cocoa.tokenizer.Tokenizer.save_all])
writes two files to the processed-data directory:

- `tokens_times.parquet` — the tokenized timelines (`tokens`, `times`, and
  optionally `numeric_values` and `hours_to_end_time`) for each subject, ordered
  by when each timeline opens and then by `subject_id`, or shuffled when
  `shuffle_rows` is set.
- `tokenizer.yaml` — the learned state (lookup table, bins, and config),
  sufficient to reconstruct the tokenizer.

## How it works

The orchestrator [`get_all`][cocoa.tokenizer.Tokenizer.get_all] runs these steps
in order:

1. [`add_ends`][cocoa.tokenizer.Tokenizer.add_ends] — insert `BOS` / `EOS`
   markers at the start and end of each subject's timeline.
2. [`add_clocks`][cocoa.tokenizer.Tokenizer.add_clocks] — optionally insert
   `CLCK//HH` tokens at configured hours of the day, read in the collation
   config's `default_timezone`.
3. [`bin_data`][cocoa.tokenizer.Tokenizer.bin_data] — discretize numeric values
   into quantile bins (`Q0`, `Q1`, …) using cut points learned by
   [`get_bins`][cocoa.tokenizer.Tokenizer.get_bins], leaving unbinned the values
   of a code without them, as one with no value in the training split.
4. [`insert_time_spacers`][cocoa.tokenizer.Tokenizer.insert_time_spacers] —
   optionally insert `TIME//…` tokens encoding the gap between consecutive
   instants, each at the later instant and ahead of the events there.
5. [`tokenize_data`][cocoa.tokenizer.Tokenizer.tokenize_data] — map the
   vocabulary to integers via the lookup table from
   [`get_lookup`][cocoa.tokenizer.Tokenizer.get_lookup], sorting simultaneous
   events by the configured `ordering` priority, with `BOS` always first and
   `EOS` always last. `UNK` is always token `0`.
6. [`shuffle_rows`][cocoa.tokenizer.Tokenizer.shuffle_rows] — optionally shuffle
   the order of subjects' rows, the same way on every run.

## Reusing a trained tokenizer

A tokenizer's learned state round-trips through
[`to_yaml`][cocoa.tokenizer.Tokenizer.to_yaml] and
[`from_yaml`][cocoa.tokenizer.Tokenizer.from_yaml], so a tokenizer trained on one
dataset can be **frozen** (`is_training=False`) and applied to another — see the
[Tokenizer Transfer](../recipes/tokenizer-transfer.md) recipe. Its config is
frozen too: `from_yaml` uses the saved config as written, read-only, without
merging in the loading tokenizer's config, its overrides, or the shipped default.

To learn a new tokenizer that keeps a trained one's tokens instead, pass its
`tokenizer.yaml` as `append_to_vocabulary` (`--append-to-vocabulary` on the
command line): its words keep their tokens, words new to it take the tokens after
them, and the config, bins, and counts are this tokenizer's own (see
[Appending to a vocabulary](../guide/tokenization.md#appending-to-a-vocabulary)).

<!-- prettier-ignore-start -->
!!! tip "It behaves like a mapping"

    A `Tokenizer` is callable and dict-like: `tkzr("EOS")` returns a token id
    (`0` for out-of-vocabulary words), `"foo" in tkzr` tests vocabulary
    membership, and `len(tkzr)` reports the vocabulary size.
<!-- prettier-ignore-end -->

::: cocoa.tokenizer
