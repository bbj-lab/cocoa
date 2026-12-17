<!-- --8<-- [start:intro] -->

<p align="center">
<img src="https://raw.githubusercontent.com/bbj-lab/cocoa/master/img/cocoa-bean.png" alt="cocoa bean" width="400" class="off-glb"/>
</p>

# Cocoa: a configurable collator and tokenizer

[![PyPI Version](https://img.shields.io/pypi/v/cocoa-tokenizer)](https://pypi.org/project/cocoa-tokenizer/)
[![DOI](https://raw.githubusercontent.com/bbj-lab/cocoa/master/img/1174829117.svg)](https://doi.org/10.5281/zenodo.20413460)
[![SWH](https://archive.softwareheritage.org/badge/origin/https://github.com/bbj-lab/cocoa/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/bbj-lab/cocoa)
[![tests](https://github.com/bbj-lab/cocoa/actions/workflows/tests.yml/badge.svg)](https://github.com/bbj-lab/cocoa/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/bbj-lab/cocoa/graph/badge.svg?token=6QXX2PE38Q)](https://codecov.io/gh/bbj-lab/cocoa)

> ☕️ Chicago's second favorite bean

## About

This library provides a configurable way to (1) collate data from multiple
sources into a single denormalized dataframe, (2) tokenize the records into
sequences of discrete integers, (3) winnow the records in preparation for
downstream inference tasks, and (4) visualize both individual records and the
tokenization process. It benefits from previous experience preparing data for
training foundation models on tokenized electronic health records. [^1] [^2] [^3]
[^4] [^5]

<!-- --8<-- [end:intro] -->

<!-- --8<-- [start:install] -->

## Installation

Install the latest release from PyPI:

```sh
pip install cocoa-tokenizer
```

This installs the `cocoa` command. To see it run end to end on public data,
follow the
[MIMIC-IV demo](https://cocoa-tokenizer.readthedocs.io/latest/recipes/mimic-iv-demo/),
which installs cocoa with its `demo` extra (on Python 3.11 to 3.14):

```sh
pip install 'cocoa-tokenizer[demo]' 'clifpy<3'
```

The extra brings [clifpy](https://pypi.org/project/clifpy/), the CLIF
consortium's Python package, which ships the demo as CLIF tables, and
`cocoa get-demo` writes them out. That command doesn't work with clifpy 3 yet,
which the extra of cocoa 26.12.0 and earlier lets in; `'clifpy<3'` keeps it out.

<!-- --8<-- [end:install] -->

## Usage

Each stage of the pipeline is a `cocoa` command, driven by a YAML config, and
`cocoa pipeline` runs the first three in turn:

```
collate  →  tokenize  →  winnow
                      ↘  visualize
```

The [documentation](https://cocoa-tokenizer.readthedocs.io/latest/) covers:

- [`cocoa collate`](https://cocoa-tokenizer.readthedocs.io/latest/guide/collation/):
  pulls raw tables into a single denormalized,
  [MEDS](https://github.com/Medical-Event-Data-Standard/meds)-like table of
  events, and splits the subjects into train, tuning, and held-out sets.
- [`cocoa tokenize`](https://cocoa-tokenizer.readthedocs.io/latest/guide/tokenization/):
  turns each subject's events into a sequence of integer tokens, with a
  vocabulary and quantile bins learned on the training split.
- [`cocoa winnow`](https://cocoa-tokenizer.readthedocs.io/latest/guide/winnowing/):
  cuts timelines into a past and a future at a threshold and flags the outcome
  tokens on each side, for evaluation.
- [`cocoa visualize`](https://cocoa-tokenizer.readthedocs.io/latest/guide/visualization/):
  draws a subject's tokenized timeline, or the learned vocabulary, as an
  interactive page.
- [`cocoa combine-datasets`](https://cocoa-tokenizer.readthedocs.io/latest/guide/combining-datasets/):
  merges processed directories into one.
- [Configuration](https://cocoa-tokenizer.readthedocs.io/latest/guide/configuration/):
  the YAML config each stage reads, and how to change its keys on the command
  line.
- The [CLI reference](https://cocoa-tokenizer.readthedocs.io/latest/api/cli/),
  with every command's options, and the
  [recipes](https://cocoa-tokenizer.readthedocs.io/latest/recipes/), worked
  examples from a run on public data to tokenizer transfer.

## Contributing

Contributions are welcome, from bug reports and typo fixes to new features. To
get started, see the
[contributing guide](https://github.com/bbj-lab/cocoa/blob/master/CONTRIBUTING.md).

## Next steps

For training models and running inference on this data, check out
[cotorra](https://github.com/bbj-lab/cotorra).

<!-- --8<-- [start:references] -->

[^1]:
    Burkhart, M. C., Ramadan, B., Liao, Z., Chhikara, K., Rojas, J. C., Parker,
    W. F., & Beaulieu-Jones, B. K. (2025). _Foundation models for electronic
    health records: Representation dynamics and transferability_.
    arXiv:2504.10422. <https://doi.org/10.48550/arXiv.2504.10422>

[^2]:
    Burkhart, M. C., Ramadan, B., Solo, L., Parker, W. F., & Beaulieu-Jones, B.
    K. (2026). Quantifying surprise in clinical care: Detecting highly
    informative events in electronic health records with foundation models. _Pac.
    Symp. Biocomput._, _31_, 173–188.
    <https://doi.org/10.1142/9789819824755_0013>

[^3]:
    Solo, L., McDermott, M. B. A., Parker, W. F., Ramadan, B., Burkhart, M. C., &
    Beaulieu-Jones, B. K. (2027). Efficient generative prediction for EHR
    foundation models: The SCOPE and REACH estimators. _Int. Conf. Learn.
    Represent. (ICLR)_
    <https://openreview.net/forum?id=I375E7ynDc&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DICLR.cc%2F2027%2FConference%2FAuthors%23your-submissions)>

[^4]:
    Lee, I., Solo, L., Burkhart, M. C., Ramadan, B., Parker, W. F., &
    Beaulieu-Jones, B. K. (2026). Representation before training: A fixed-budget
    benchmark for generative medical event models. _Mach. Learn. Health (ML4H)_
    <https://doi.org/10.48550/arXiv.2604.16775>

[^5]:
    Burkhart, M. C., Solo, L., Lee, I., Charles, S., Liao, Z., Chhikara, K.,
    Therese, D., Liao, W.-T., Gao, C. A., Parker, W. F., & Beaulieu-Jones, B. K.
    (2026). _Federated generative event models for tokenized electronic health
    records_. arXiv:2608.02939. <https://doi.org/10.48550/arXiv.2608.02939>

<!-- --8<-- [end:references] -->

<!--

Run in tmux:
```
tmux new -s co || tmux a -t co
```

Format:
```sh
ruff format .
ruff check . --fix
```

Send to bbj-lab1:
```
rsync -avht \
 --delete \
 --exclude "output" \
 --exclude "data-raw" \
 --exclude "processed/" \
 --exclude ".venv" \
 --exclude ".idea" \
 ~/Documents/chicago/cocoa \
 bbj-lab1:~
```


Send to randi:
```
for d in data-raw processed; do
	ln -s /gpfs/data/bbj-lab/users/burkh4rt/$d $d
done
```
```
rsync -avh \
 --exclude "output" \
 --exclude "processed" \
 --exclude "data-raw" \
 --exclude "logs" \
 --exclude "wandb" \
 --exclude ".venv/" \
 --exclude ".idea/" \
 ~/Documents/chicago/cocoa \
 randi:/gpfs/data/bbj-lab/users/burkh4rt
```

Make docs:
```
zensical build
zensical serve --dev-addr 127.0.0.1:8001
```

Make tag and send to pypi and testpypi (pushing a `v*` tag runs
`.github/workflows/publish.yml`, which builds and uploads to both):
```
git tag -s v26.12.0 -m "mergeable vocabularies"
git push origin v26.12.0
```
-->
