---
description:
    Turn collated events into integer timelines with cocoa tokenize, which bins
    numeric values by quantile and learns its vocabulary from the training split
    alone.
---

# Tokenization

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cocoa tokenize`
>
> Reads `meds.parquet` and `subject_splits.parquet` in the processed data
> directory `-p` and writes `tokens_times.parquet` and `tokenizer.yaml` there
> (see the [CLI reference](../api/cli.md#cocoa-tokenize) for every option):
>
> ```sh
> cocoa tokenize -p processed/demo
> ```
>
> With `--tokenizer-home` (`-t`) pointing at a `tokenizer.yaml`, it applies that
> tokenizer instead of learning one, as in the
> [tokenizer transfer recipe](../recipes/tokenizer-transfer.md). With
> `--append-to-vocabulary` pointing at one, it learns a tokenizer that keeps that
> one's tokens (see [Appending to a vocabulary](#appending-to-a-vocabulary)).
<!-- prettier-ignore-end -->

The tokenizer consumes the collated parquet output and converts events into
integer token sequences suitable for sequence models. It:

1. Adds `BOS` / `EOS` (beginning/end-of-sequence) tokens to each subject's
   timeline.
2. Optionally inserts configurable clock tokens to mark the passage of time.
3. Computes quantile-based bins for numeric values (from training data only).
4. Optionally inserts configurable time spacing tokens between events.
5. Maps codes (and optionally their binned values) to integer tokens via a
   vocabulary that is formed during training and is frozen for tuning/held-out
   data.
6. Aggregates per-subject token sequences according to time, and then
   configurable sort order.

The bins and the vocabulary are learned from the training split alone. One
without timelines, as a dataset too small to split can leave, teaches no words,
so `cocoa tokenize` warns that every word tokenizes as `UNK` (`0`), or, when
[appending to a vocabulary](#appending-to-a-vocabulary), that only its words have
tokens.

Tokenization is driven by its own YAML config (the package ships a default; see
[`./src/cocoa/config/tokenization.yaml`](https://github.com/bbj-lab/cocoa/blob/master/src/cocoa/config/tokenization.yaml))
that specifies:

- `n_bins` — number of quantile bins for numeric values (`10`, deciles, in the
  shipped config). A code with no numeric value in the training split gets no
  bins, so its values in the other splits stay unbinned and tokenize as the code
  alone.
- `fused` — whether to fuse the code, binned value, and text value into a single
  token (`true`, the default) or keep them as separate tokens (`false`).
- `include_numeric_values` — whether to include raw numeric values alongside
  tokens in the output (`false` by default).
- `min_training_ct` — minimum number of times a word must occur in the training
  split to earn a place in the vocabulary. `0` (the default) disables the
  threshold and keeps every word seen while training. Raise it to prune the long
  tail of one-off codes. Structural tokens (`BOS`, `EOS`, and any `CLCK//` or
  `TIME//` tokens) are exempt and always learned, and so are the words of an
  appended vocabulary, which keep their tokens however rare (see
  [Appending to a vocabulary](#appending-to-a-vocabulary)).
- `include_hours_to_end_time` — whether to include, alongside tokens, the
  fractional hours from each token to its subject's `end_time` as recorded in
  `subject_splits.parquet` (`false` by default). Values count down toward the end
  time and go negative for tokens beyond it, which the `EOS` and time spacing
  tokens of a timeline running past `end_time` can be.
- `shuffle_rows` — whether to shuffle the order of subjects' rows in
  `tokens_times.parquet` (`false` by default). Each subject's row is unchanged;
  only the order of rows changes, the same way on every run.
- `ordering` — the priority order of code prefixes when sorting events within the
  same timestamp. `BOS` always opens the timeline and `EOS` always ends it,
  wherever the list puts them, if at all. A prefix missing from it sorts after
  the listed ones, and events that tie sort by their words, so an empty
  `ordering` sorts the events at each timestamp by word alone. If `TIME` is
  missing, time spacing tokens instead sort first, so they still open their
  instant.
- `insert_spacers` — whether to insert time spacing tokens between events
  (`false` by default). Each marks the gap between two consecutive instants and
  opens the later one, ahead of the events there.
- `spacers` — mapping of time intervals (e.g., `5m-15m`, `1h-2h`) to their lower
  bounds in minutes, used for time spacing tokens. List them in ascending order
  of their bounds: a gap takes the label listed in its bucket's place, so the
  tokenizer refuses bounds out of order. A tokenizer saved by an earlier release,
  which took them, labels gaps by its spacers as listed when reused.
- `insert_clocks` — whether to insert clock tokens at the hours in `clocks`
  (`false` by default).
- `clocks` — list of hour strings (e.g., `00`, `04`, ...) at which to insert
  clock tokens. Hours are read in the collation config's `default_timezone`, so
  across a daylight-saving shift a repeated hour yields two tokens and a skipped
  hour yields none.

**Example configuration** (the shipped one, abridged):

```yaml
n_bins: !!int 10
fused: !!bool true
include_numeric_values: !!bool false
min_training_ct: !!int 0
include_hours_to_end_time: !!bool false
shuffle_rows: !!bool false

ordering: # of prefixes at one time, first to last
    - BOS # always first
    - TIME
    - CLCK
    - AGE
    …
    - DSCG
    - LABEL
    - EOS # always last

insert_spacers: !!bool false
spacers: # lower bound of each gap, in minutes
    5m-15m: 5 # produces token TIME//5m-15m
    15m-1h: 15
    …
    6mt+: 262980

insert_clocks: !!bool false
clocks:
    - !!str 00 # produces token CLCK//00
    - !!str 04
    …
```

## Appending to a vocabulary

To learn a tokenizer that keeps the tokens of one learned before, such as the one
a model was trained with, pass that tokenizer's `tokenizer.yaml` with
`--append-to-vocabulary`:

```sh
cocoa tokenize -p processed/demo \
    --append-to-vocabulary processed/other/tokenizer.yaml
```

Every word of its vocabulary keeps its token, and the words new to it, learned on
this training split as usual, take the tokens after its last, in alphabetical
order. Appended to a vocabulary that gives `a` token 1 and `b` token 2, a
training split whose one timeline holds `a`, `c`, `c`, `a` keeps `a` at 1 and `b`
at 2, and numbers the new words `BOS`, `EOS`, and `c` 3, 4, and 5; `UNK` stays 0.

- The words appended to stay in the vocabulary however rarely this training split
  has them: `min_training_ct` drops only new words, and a word the split never
  has keeps its token with a count of `0`, so it tokenizes as itself, not as
  `UNK`, wherever it turns up in the tuning or held-out data.
- Only the vocabulary carries over. The config is this run's (the shipped default
  or `-c`, with any overrides), and bins are learned afresh, so a binned word
  like `VTL//heart_rate_Q3` keeps its token but may now span other values. A code
  this training split gives no numeric value gets no bins, so its binned words go
  unused, and its values tokenize as the code alone. Words match only as spelled,
  so use the same `fused`, `n_bins`, spacers, and clocks as the tokenizer
  appended to, or few of its words will recur.
- Only the `lookup` of the `tokenizer.yaml` is read, so any yaml will do whose
  `lookup` numbers its words 1, 2, 3, and so on, each its own token and none
  skipped, with `UNK`, if listed, at `0`. A lookup with a gap is refused, since a
  model sized by the number of words would have no room for its last tokens.
- It can't be combined with `--tokenizer-home`, which applies a tokenizer instead
  of learning one.
- To give several datasets one vocabulary, append each in turn to the vocabulary
  of the one before, and then each again to the last one's, as in the
  [aggregated vocabulary recipe](../recipes/aggregated-vocabulary.md).

## Outputs

- `tokens_times.parquet` gives one row per subject, ordered by when each timeline
  opens and then by `subject_id` (or shuffled, under `shuffle_rows`). By default
  it has three columns:
    - `subject_id`
    - `tokens` — the integer token sequence for the subject's timeline.
    - `times` — a parallel list of timestamps, one per token, indicating when
      each event occurred.

    A `numeric_values` column, holding the corresponding values for numeric value
    tokens, is added only when `include_numeric_values` is set, and an
    `hours_to_end_time` column only when `include_hours_to_end_time` is.

    For the demo, the table looks like this:

    ```
    ┌────────────┬───────────────────┬─────────────────────────────────┐
    │ subject_id ┆ tokens            ┆ times                           │
    │ ---        ┆ ---               ┆ ---                             │
    │ str        ┆ list[u32]         ┆ list[datetime[μs, UTC]]         │
    ╞════════════╪═══════════════════╪═════════════════════════════════╡
    │ 25563031   ┆ [88, 5, … 105]    ┆ [2110-04-11 20:08:00 UTC, 2110… │
    │ 20291550   ┆ [88, 1103, … 105] ┆ [2110-11-30 09:45:00 UTC, 2110… │
    │ …          ┆ …                 ┆ …                               │
    │ 21477991   ┆ [88, 1105, … 105] ┆ [2201-12-11 08:04:13 UTC, 2201… │
    └────────────┴───────────────────┴─────────────────────────────────┘
    ```

    In this example, token 88 corresponds to the beginning-of-sequence token
    (`BOS`), token 105 to the end-of-sequence token (`EOS`), and the tokens in
    between correspond to the subject's clinical events in chronological order
    (with ties broken by the configured `ordering`). In fused mode each event is
    a single token; in unfused mode an event with a binned value becomes two
    tokens (code + quantile bin).

- `tokenizer.yaml` is a plain yaml file that contains information about the
  configuration, learned vocabulary, and bins. This file is sufficient to
  reconstitute the tokenizer object. Currently, there's an entry for the lookup
  that maps strings to tokens:

    ```yaml
    lookup:
      UNK: 0
      ADMN//direct: 1
      ADMN//ed: 2
      ADMN//elective: 3
      AGE//age_Q0: 4
      …
    ```

    and an entry for bin cutpoints, listed by code:

    ```yaml
    bins:
      LAB-RES//platelet_count:
        - 40.0
        - 76.0
        - 108.0
        - 135.0
        - 158.0
        - 189.0
        - 229.0
        - 282.0
        - 348.0
      VTL//heart_rate:
        - 67.0
        - 75.0
        - 80.0
        - 84.0
        - 89.0
        - 94.0
        - 100.0
        - 105.0
        - 113.0
      …
    ```

    The lists following each key correspond to the cutpoints for the associated
    category.

<!-- prettier-ignore-start -->
> [!TIP]
> To train a generative event model on this data, check out our configurable
> trainer: [🦜 cotorra](https://pypi.org/project/cotorra/)
<!-- prettier-ignore-end -->
