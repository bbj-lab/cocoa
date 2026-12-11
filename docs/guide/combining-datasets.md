---
description:
    Merge processed data directories, such as the timelines of two hospitals,
    into one with cocoa combine-datasets, after tokenizing them all with one
    tokenizer.
---

# Combining datasets

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cocoa combine-datasets`
>
> Reads the processed data directories it's given and writes them, combined, to
> the directory `-o` (see the
> [CLI reference](../api/cli.md#cocoa-combine-datasets) for every option):
>
> ```sh
> cocoa combine-datasets processed/demo-2011-2013 processed/demo-2014-2016 \
>     -o processed/demo-combined
> ```
<!-- prettier-ignore-end -->

`cocoa combine-datasets` merges processed directories into one, such as the
timelines of two hospitals, or, as above, of the two periods that the
[tokenizer transfer recipe](../recipes/tokenizer-transfer.md) splits the demo
into.

Each parquet file of the first directory (`meds.parquet`,
`subject_splits.parquet`, `tokens_times.parquet`, and any
`{split}_for_inference.parquet`) is concatenated with the file of the same name
in each of the others, and its rows are shuffled, the same way on every run. Each
subject keeps the split it had, so the combined splits are the inputs' splits put
together, not a fresh split of the combined subjects.

The output gets the first directory's `tokenizer.yaml`, so every input's tokens
have to mean what that tokenizer's do: tokenize each of the others with
`--tokenizer-home` pointing at the first's `tokenizer.yaml`, or give all of them
one vocabulary, as in the
[aggregated vocabulary recipe](../recipes/aggregated-vocabulary.md). The inputs'
`tokenizer.yaml` files are compared, but a difference isn't refused:
`combine-datasets` warns of a `Configuration mismatch`, logs the keys that
differ, and combines the inputs anyway. A tokenizer loaded with
`--tokenizer-home` records `is_training: false` where the one it came from
records `true`, so expect that key in the warning. Inputs given one vocabulary
differ in `bins` and `counts` instead, since each learned its own, and the output
keeps only the first input's. Any other key means the inputs were tokenized
differently, and their tokens don't mean the same thing.

A few more things to know:

- Subject ids must not repeat across the inputs. `combine-datasets` doesn't
  check, but `cocoa winnow` then fails on the combined directory, since it pairs
  each timeline with a single row of `subject_splits.parquet`.
- The first directory decides which files are combined: a parquet file only a
  later directory has is left out, and one that a later directory lacks is an
  error. Likewise, a column only the first input has is filled with nulls for the
  others, but a column only a later input has is an error, so list the input with
  the most columns first.
- A number the inputs store at different types, such as an `age_at_admission`
  that one site records as an integer and another as the midpoint of an age
  group, is combined at a type that holds all their values: `Float64` if any
  input stores a float, else the narrowest integer type wide enough for each. If
  there is none, combining fails with a `SchemaError`, as for a `UInt64` beside a
  signed integer, or an integer beyond ±2<sup>53</sup> beside a float, since past
  that a `Float64` can't hold every integer exactly. Numbers inside lists keep
  the first input's type, widened only losslessly, so a list of integers beside a
  list of floats fails as well.
- A column that an input stores as `Null`, holding only nulls, takes its type
  from the other inputs.
- Inputs collated with different `default_timezone` or `default_time_unit` values
  can't be combined; polars fails with a `SchemaError`.
