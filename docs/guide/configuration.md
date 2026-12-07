---
description:
    The YAML config that drives each stage, how to pass your own with -c, or one
    per stage to cocoa pipeline, and how to change single keys on the command
    line.
---

# Configuration

<!-- prettier-ignore-start -->
> [!EXAMPLE] `-c` and overrides
>
> Give a stage's command a config file of your own with `-c`, in place of the
> shipped default, and change single keys by listing them after its options:
>
> ```sh
> cocoa tokenize -p processed/demo -c tokenization.yaml n_bins=5
> ```
<!-- prettier-ignore-end -->

Each stage (collation, tokenization, winnowing, and visualization) is driven by a
YAML config. The package ships a default for each under
[`src/cocoa/config/`](https://github.com/bbj-lab/cocoa/tree/master/src/cocoa/config).
A config file of your own, passed with `-c` (or, to `cocoa pipeline`, with
`--collation-config`, `--tokenization-config`, and `--winnowing-config`),
replaces the default rather than merging into it, and you can change individual
keys on the command line (see [Overriding config keys](#overriding-config-keys)).

## Overriding config keys

To change a few keys without writing a new config file, list them after a
command's options, as dotted paths into its config:

```sh
cocoa tokenize -p processed/demo n_bins=5 insert_spacers=true
```

`cocoa pipeline` takes them too, each key starting with the stage it's for:

```sh
cocoa pipeline -r data-raw/demo -p processed/demo \
    collation.default_timezone=America/New_York tokenization.n_bins=5 \
    '~winnowing.threshold.duration_s' winnowing.threshold.first_occurrence=XFR-IN//icu
```

It checks every stage's overrides, and resolves every stage's `${...}`
interpolations, before collating. So a winnowing override that can't be read, or
a `${...}` that names a missing key, fails at once rather than after the first
two stages have run.

The syntax borrows from
[Hydra's](https://hydra.cc/docs/advanced/override_grammar/basic/):

- `key=value` sets a key, adding it if it isn't there, e.g. a
  `horizon_after_threshold_s` for winnowing. Keys aren't checked against the
  config, so a misspelled one is added quietly and does nothing. A leading `+` or
  `++`, as Hydra marks an addition, is accepted and ignored.
- `~key` deletes a key.

Overrides apply in order to the config file passed with `-c` (or to the shipped
default when none is). Values are read as YAML: `0.5` is a float, `[a, b]` a
list, and `{train_frac: 0.5}` a block, merged into any block already there.

A few things to know:

- Setting a key to `null` doesn't switch it off where its presence is what
  counts. The winnower uses whichever of `threshold.duration_s`,
  `threshold.after_start_time_s`, and `threshold.first_occurrence` is there (the
  first in that order, if several are), so switching between them takes `~` on
  one and setting the other, as above. Setting `threshold.after_start_time_s`
  alone changes nothing, since the shipped `threshold.duration_s` outranks it.
- Lists are replaced whole: `entries` can't be edited one item at a time, so a
  change to an entry calls for a config file.
- YAML decides each value's type, so quote what has to stay a string:
  `'clocks=["00", "12"]'`, since an unquoted `00` is the number 0, and
  `'other_color="#737373"'`, since an unquoted `#` starts a comment.
- With `--tokenizer-home`, the loaded tokenizer's saved config is used as
  written: it is frozen, so neither overrides nor `-c` apply, and nothing from
  the shipped default is merged in (`cocoa tokenize` says so when given either).
- A value of `${key}` takes the value of `key`, a dotted path from the config's
  top, and `n-${key}` puts it in a string. A stage resolves these once its
  overrides and options are in. So the value follows an override of the key it
  names, a missing key fails before the stage runs, and the config the tokenizer
  saves in `tokenizer.yaml` holds plain values. A YAML alias (`*name`) is
  different: it copies its anchor's value as the file is read, so it doesn't
  follow an override of the anchor.
- Quote anything containing `$`, which the shell would otherwise expand, and, in
  zsh, anything starting with `~`, which zsh reads as a directory name and fails
  on.
