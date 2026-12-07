---
description:
    Reference for Collator, the pipeline's first stage, which collates a
    dataset's raw tables into a single MEDS-like stream of events, one row per
    event.
---

# Collator

<!-- prettier-ignore-start -->
!!! example "`cocoa collate`"

    Runs the collator from the command line, reading the tables in the raw data
    directory `-r` and writing `meds.parquet` and `subject_splits.parquet` to
    the processed data directory `-p` (see the
    [CLI reference](cli.md#cocoa-collate) for every option):

    ```sh
    cocoa collate -r data-raw/demo -p processed/demo
    ```
<!-- prettier-ignore-end -->

The `Collator` is the first stage of the pipeline. It collects the many raw
tables that make up a dataset (parquet or csv) and **collates** them into a
single, denormalized event stream in a MEDS-like format: one row per event, with
a uniform schema of `subject_id`, `time`, `code`, `numeric_value`, and
`text_value`.

Which tables to read, how to filter and aggregate them, and how each event maps
onto a `code` are all driven by a collation config (`collation.yaml`). Timestamps
are normalized along the way to timezone-aware datetimes in the config's
`default_timezone` (`UTC` if unset): columns that already carry a timezone are
converted instant-preserving, while columns that don't are assumed to be local
times in that zone. An ambiguous local time takes the later instant; one that a
daylight-saving shift skips over raises.

## What it produces

Running the collator (via [`save_all`][cocoa.collator.Collator.save_all]) writes
two files to the processed-data directory:

- `meds.parquet` — the collated events for every subject.
- `subject_splits.parquet` — a `train` / `tuning` / `held_out` assignment for
  each subject, made by ordering subjects (or, with `group_id`, groups) and
  cutting that order at the fractions in the config. Under
  `subject_splits.how: time_based` (the default) they're ordered by their
  earliest reference `start_time`, ties broken by id; under `uniformly_random`,
  by the SHA-256 digest of their id, an order as good as a random shuffle but the
  same every run.

## How it works

1. [`get_reference_frame`][cocoa.collator.Collator.get_reference_frame] builds a
   per-subject "spine" (for example, a hospital stay with a start and end time),
   optionally joining in augmentation tables.
2. [`get_entry`][cocoa.collator.Collator.get_entry] turns one configured event
   type into standardized token rows — loading its table (or, for a `REFERENCE`
   entry, starting from the reference frame) and applying its options, building
   the `code` string, casting values, and optionally restricting events to the
   reference window.
3. [`get_all`][cocoa.collator.Collator.get_all] concatenates every configured
   entry into the full event stream, then
   [`drop_events_outside_window`][cocoa.collator.Collator.drop_events_outside_window]
   drops events further than `max_lookback_days` before or `max_lookahead_days`
   after their subject's reference window, if either is set.
4. [`get_subject_splits`][cocoa.collator.Collator.get_subject_splits] assigns the
   data splits.

<!-- prettier-ignore-start -->
!!! warning "Config files are trusted input"

    Collation configs may contain Polars expression _strings_ (for filters,
    added columns, and aggregations) that are evaluated at load time. These
    run through
    [`slightly_safer_eval`][cocoa.collator.Collator.slightly_safer_eval],
    which restricts the available namespace but is **not** secure against
    malicious input. Only run configs you trust.
<!-- prettier-ignore-end -->

::: cocoa.collator
