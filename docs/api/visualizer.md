---
description:
    Reference for Visualizer, which renders a subject's tokenized timeline, or
    the learned vocabulary, as a self-contained, interactive html page.
---

# Visualizer

<!-- prettier-ignore-start -->
!!! example "`cocoa visualize`"

    Runs the visualizer from the command line, reading the processed data
    directory `-p` and drawing a subject's timeline, or, given no subject id,
    the vocabulary, then serving the page on localhost or saving it with
    `--export-html` (`-e`) or `--export-pdf` (see the
    [CLI reference](cli.md#cocoa-visualize) for every option):

    ```sh
    cocoa visualize 27708593 -p processed/demo --open
    cocoa visualize -p processed/demo -e vocabulary.html
    ```
<!-- prettier-ignore-end -->

The `Visualizer` renders one subject's tokenized timeline as a self-contained,
interactive html page, so you can see what tokenization made of a timeline, and
renders the learned vocabulary as another (see
[The vocabulary page](#the-vocabulary-page)). It is not a pipeline stage: it only
reads what the stages wrote to the processed-data directory. Its behavior is
driven by a visualization config (`visualization.yaml`), which controls how the
pages look, not what data they show.

## What it reads

From the processed-data directory:

- `tokenizer.yaml` — the vocabulary, bins, and tokenization config, used to
  decode each token back into a code, a bin, and a text value.
- `tokens_times.parquet` — the subject's tokens and times, plus `numeric_values`
  and `hours_to_end_time` when the tokenizer wrote them.
- `subject_splits.parquet` (if present) — the subject's split, start and end
  times, and any pass-through columns, shown as subject details.
- `meds.parquet` (if present) — numeric values, matched back to their tokens when
  the timeline was tokenized without `include_numeric_values`.
- `{split}_for_inference.parquet` (if present, and only when `show_winnowing` is
  on) — where the [Winnower](winnower.md) split the timeline into past and
  future, and its outcome flags.

It reads a processed directory from any release since 26.6.2; 26.6.0 and 26.6.1
fail before writing `tokenizer.yaml`. The page leaves out whatever an older
release didn't write. Before 26.9.1, `subject_splits.parquet` has no start or
end times, and `tokenizer.yaml` has no training counts, so the prefixes with the
most vocabulary words take the first palette colors. Before 26.9.0, times were
stored without a time zone, meaning UTC, and the page shows them in UTC.

## What it produces

[`render`][cocoa.visualizer.Visualizer.render] returns the page as one html
string, with its styles, script, fonts, and data inlined, so it works offline and
loads nothing from the network. [`save`][cocoa.visualizer.Visualizer.save] writes
it to a file. From the command line, `cocoa visualize` serves the page on
localhost, or saves it with `--export-html`.

A saved page is all anyone needs to see what you see: send the one file, and they
can open it in any current web browser, offline, without cocoa or the processed
data. Times show in the data's time zone, not the viewer's. Email and file
previews often show html without running its script, so until the timeline is
drawn the page shows a note asking to open the file in a web browser instead.

[`render_pdf`][cocoa.visualizer.Visualizer.render_pdf] draws the same timeline as
a static pdf, and [`save_pdf`][cocoa.visualizer.Visualizer.save_pdf] writes it to
a file (`cocoa visualize --export-pdf`). A pdf opens anywhere, in a phone's
message preview as readily as in a pdf reader, which makes it the file to send
when the recipient may not open html in a browser; send both, and they can open
the html to explore. Its first page shows the subject and every lane of the whole
timeline; the pages after give every code a row of its own, with binned values at
the height of their quantile, and then list the events, as many as the page's
table shows at once. It is set in the page's font, Gotham, which it embeds, with
codes and tokens in Courier, one of pdf's standard fonts; a character the font lacks
prints as `?`.

## The vocabulary page

[`render_vocabulary`][cocoa.visualizer.Visualizer.render_vocabulary] draws what
tokenization learned rather than one subject, as one html string, and
[`save_vocabulary`][cocoa.visualizer.Visualizer.save_vocabulary] writes it to a
file (`cocoa visualize` without a subject id, which serves it or, with
`--export-html`, saves it). Like the timeline, it is self-contained, and it
colors each prefix as its lane in a timeline. Its tabs show:

- each binned code's values in the training split, the values the tokenizer
  learned its bins on, as a histogram with the cut points drawn across it, and
  how many of its bins hold values, since cut points that tie leave the bins
  between them empty. A code with at most 50 distinct values gets a bar per
  value, and one with more about 50 buckets of a round width; its most extreme
  values, beyond the bulk of the rest, are counted rather than drawn. Opened, a
  code lists its bins, with each one's range, training count, and word. The
  values are binned again as [`bin_data`][cocoa.tokenizer.Tokenizer.bin_data]
  bins them;
- every word, with its token, bin, text value, and training count;
- each prefix, with its words, codes, and share of the training tokens;
- the timelines by split, as `cocoa tokenize --verbose` summarizes them: their
  numbers of timelines, tokens, and `UNK` tokens, their lengths and durations,
  and their first and last events; and
- the tokenizer's config, as `tokenizer.yaml` saved it.

The values come from `meds.parquet`, and the training split from
`subject_splits.parquet`. Without either, the page draws each bin's training
count from the counts of its words, which a fused `tokenizer.yaml` written since
26.9.1 records, or else just the cut points. A tokenizer applied with
`cocoa tokenize --tokenizer-home` keeps the training counts of the data it was
learned on, so the page marks it as transferred and draws the directory's own
training split against its bins.

[`render_vocabulary_pdf`][cocoa.visualizer.Visualizer.render_vocabulary_pdf]
draws the same vocabulary as a static pdf, and
[`save_vocabulary_pdf`][cocoa.visualizer.Visualizer.save_vocabulary_pdf] writes it
to a file (`cocoa visualize --export-pdf` without a subject id), to send where
html may not open, as for a timeline. It lays out what the tabs show, one after
another: first the vocabulary's size, its prefixes, and its timelines by split,
with the histograms of every split's lengths and durations, where the page draws
one split at a time; then each binned code's histogram beside a row per bin, as
the page shows a code opened; then the words and the tokenizer's config. It draws
the first 500 binned codes and lists the first 2,000 words.

Neither file holds anyone's timeline, but both summarize the training data, down
to each code's least and greatest value and each split's first and last event, so
share them as you would such statistics.

## Configuring the page

Every section of `visualization.yaml` is optional, and an empty one means none:

- `show_winnowing` — whether to show where the winnower split the timeline: the
  threshold and the shaded future in the plot, the future tokens, and a summary
  near the bottom of the page of which outcomes it flagged in the past and the
  future. Off by default, so the page shows none of it;
  `cocoa visualize --show-winnowing` turns it on without a config of your own.
- `lanes` — the rows of the timeline, top to bottom, each grouping one or more
  code prefixes under a name and a color.
- `palette` — colors for prefixes that no lane claims. Each such prefix gets a
  lane of its own, and the most frequent in training take the first colors, so a
  prefix keeps its color across a dataset's subjects.
- `other_color` — the color of prefixes past the end of the palette, and of
  `UNK`.
- `prefixes` — what each prefix denotes, shown on hover.
- `descriptions` — fuller descriptions of codes, keyed by the code without its
  bin or text value. Keys may be `fnmatch` patterns; an exact key wins over a
  pattern.

<!-- prettier-ignore-start -->
!!! note "Naming new prefixes"

    `cocoa visualize` lists the vocabulary prefixes that no lane claims. To name
    and color them, list them under `lanes` in a config passed with `-c`. A `-c`
    config replaces the packaged default rather than merging into it, so start
    from a copy of the default.
<!-- prettier-ignore-end -->

::: cocoa.visualizer
