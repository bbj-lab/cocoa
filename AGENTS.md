# AGENTS.md

Guidance for coding agents (and humans) working in this repository.

## What this is

**Cocoa** (`cocoa-tokenizer` on PyPI, imported as `cocoa`) is a pipeline and CLI,
driven entirely by YAML config, that turns raw event tables (originally
electronic health records) into tokenized timelines for training and evaluating
generative sequence models. Companion projects in the same lab:
[cotorra](https://github.com/bbj-lab/cotorra) (trainer, which reads these
outputs) and coreopsis. User-facing reference (data formats, every flag and
config key) lives in the user guide ([docs/guide/](docs/guide/)) and the CLI
reference ([docs/api/cli.md](docs/api/cli.md)); this file covers working on the
code.

Each stage is a `Configurable` with a shipped default config in
[src/cocoa/config/](src/cocoa/config/), and data flows stage to stage through
files in `--processed-data-home`:

1. **Collate** ([collator.py](src/cocoa/collator.py)): raw parquet/csv tables →
   MEDS-like `(subject_id, time, code, numeric_value, text_value)` events and
   train/tuning/held_out subject splits → `meds.parquet`,
   `subject_splits.parquet`
2. **Tokenize** ([tokenizer.py](src/cocoa/tokenizer.py)): events → integer tokens
   plus BOS/EOS and optional clock/time-spacer tokens, with a vocabulary and
   quantile bins learned **on the training split only**, then frozen →
   `tokens_times.parquet`, `tokenizer.yaml`
3. **Winnow** ([winnower.py](src/cocoa/winnower.py)): splits held-out timelines
   at a threshold into past/future and flags outcome tokens →
   `{split}_for_inference.parquet`. `-o <dir>` writes these to `<dir>` instead,
   after copying the processed dir's other top-level files there, so one dataset
   can be winnowed under several configs.

**Visualize** ([visualizer.py](src/cocoa/visualizer.py),
[pdf.py](src/cocoa/pdf.py), [assets/](src/cocoa/assets/)) only reads those
outputs: it draws one subject's timeline or, given no subject id, the learned
vocabulary, as a self-contained html page or a pdf. **`cocoa get-demo`**
([demo.py](src/cocoa/demo.py)) writes the public data the docs run on: the
MIMIC-IV demo's CLIF tables that [clifpy](https://pypi.org/project/clifpy/)
ships, plus four tables it derives from them as the CLIF-MIMIC ETL does. clifpy
is the optional `demo` extra, imported only when that command runs.

## Commands

```sh
# Dev install (Python >= 3.11)
python -m venv .venv && . .venv/bin/activate
pip install -e '.[all]'          # all = dev + docs + test extras
pip install -e '.[all,demo]'     # plus clifpy, for cocoa get-demo (Python <= 3.14)
cocoa get-demo -r data-raw/demo  # the MIMIC-IV demo's CLIF tables, from clifpy

# The pipeline, or one stage (collate | tokenize | winnow); -h for help
cocoa pipeline -r <raw-data-home> -p <processed-data-home> [--verbose]
cocoa <stage> -c <config.yaml> ...        # -c replaces the stage's shipped default
cocoa <stage> ... n_bins=5 '~key'         # trailing overrides edit single keys of it
cocoa pipeline ... tokenization.n_bins=5  # in pipeline, each key names its stage
cocoa winnow -p <processed-data-home> -o <dir>  # winnowed files go to <dir>
cocoa combine-datasets <dir> <dir> ... -o <output-dir>
cocoa --version                           # cocoa, python, and each dependency
# One subject's timeline, or the vocabulary given no id; serves on 127.0.0.1:8765
cocoa visualize [<subject-id>] -p <processed-data-home> [--open | -e out.html]

ruff format . && ruff check . --fix  # before committing; CI doesn't run ruff
pytest [--cov]                       # --cov: line and branch coverage, as in CI
pytest -n auto [--cov]               # the same, in parallel (pytest-xdist), as in CI
zensical build [--strict]            # docs; --strict fails on a broken link or anchor
zensical serve --dev-addr 127.0.0.1:8001

# JOSS paper draft → joss-submission/paper.pdf (CI: .github/workflows/draft-pdf.yml)
(cd joss-submission && docker run --rm --volume $PWD:/data --user $(id -u):$(id -g) --env JOURNAL=joss openjournals/inara)

# Release: bump pyproject.toml `version`, commit, then push a signed tag for it
git tag -s vYY.M.patch -m "message" && git push origin vYY.M.patch
```

## Tests and CI

Tests use synthetic data only: [tests/synth.py](tests/synth.py) generates
CLIF-like raw data, and [tests/conftest.py](tests/conftest.py) builds from it a
session-scoped `pipeline` fixture (collate → tokenize → winnow once, on the
shipped defaults), a per-test `runner` that reruns stages with overridden configs
in a tmp dir, and the helpers several test files share. When you change behavior,
add or update a test first; run the suite locally before committing.

- `pythonpath` (in [pyproject.toml](pyproject.toml)) puts `src` ahead of
  site-packages so tests always exercise the working tree, even beside a stale
  installed cocoa; don't drop it.
- Beyond the fixtures, no test may depend on a shipped config carrying
  dataset-specific items (a lane, a prefix name, a code description); such a test
  writes its own config, like `VIZ_CFG` in
  [tests/test_visualizer.py](tests/test_visualizer.py).
- Pass console output through conftest's `plain()` before substring checks: typer
  styles help and errors when `GITHUB_ACTIONS` is set, and rich styles everything
  under `FORCE_COLOR` or `PY_COLORS`, so raw checks fail in CI.
- CI runs the suite in parallel (`pytest -n logical`, from pytest-xdist): each
  worker process builds the session- and module-scoped fixtures for itself and
  runs whichever tests it's handed, so no test may rely on another having run
  before it.
- Known bugs not yet fixed are pinned by passing tests that assert today's
  behaviour, marked `BUG (current behaviour asserted):` or `BUG:`. Grep `tests/`
  for them before reporting a bug, and flip the pinned test when you fix one.
- Most modules keep an `if __name__ == "__main__"` block that self-tests against
  a local processed dataset (`./processed/mimic/`, or the public
  `./processed/demo/` built by
  [docs/recipes/mimic-iv-demo.md](docs/recipes/mimic-iv-demo.md)); run
  `python -m cocoa.tokenizer` and the like. Coverage skips them, as CI lacks the
  data; leave them.

CI ([tests.yml](.github/workflows/tests.yml)) runs pytest weekly and on each push
and pull request that touches more than [joss-submission/](joss-submission/), on
Python 3.11–3.15 and once more on 3.11 with each dependency at its lowest allowed
version. Keep the matrix in step with `requires-python`, keep `after_n_builds` in
[codecov.yml](codecov.yml) equal to its size, and raise a floor in
[pyproject.toml](pyproject.toml) when code needs a newer dependency or the lowest
job fails. Coverage goes to Codecov by OIDC (no token) and is informational only:
don't add a threshold or make the upload required. Comments in tests.yml and
pyproject.toml explain the per-version exceptions (deepdiff 9.1 on 3.15, the
`demo` extra left out on 3.15 and in the lowest job, and that extra's `clifpy<3`
and `duckdb<2` caps).

## Architecture notes

- **Config resolution** ([configurable.py](src/cocoa/configurable.py)): a stage
  loads its `-c` config if given, else the shipped default, edits it with the
  trailing overrides, then merges non-`None` kwargs on top. The two YAMLs are
  never merged, so a `-c` config that omits a key does **not** inherit it from
  the default. Last, it resolves `${...}` interpolations in place, so a key
  naming another follows whichever layer set it, a missing one fails at once, and
  what's saved (`tokenizer.yaml`'s `cfg`) is plain values. `cocoa pipeline`
  resolves every stage's config before running any. Tie one key to another with
  `${key}`, never a YAML alias, which copies its anchor as the file is read, so
  an override of the anchor leaves it behind. Read `Configurable.__init__` before
  changing merge logic.
- **Overrides** (`apply_overrides`, shared with cotorra): `key=value` sets a key,
  adding it if absent (so a typo adds a stray key rather than failing), `~key`
  deletes one, and a leading `+`/`++` is ignored. Where presence is what counts
  (the winnower's `threshold` keys), `key=null` leaves the key present.
  `cocoa pipeline` routes each override by its first key (`collation.`,
  `tokenization.`, `winnowing.`).
- **`--tokenizer-home`** reuses a trained tokenizer, whose vocabulary and bins
  stay frozen (`UNK` is always token `0`). `Tokenizer.from_yaml` takes its saved
  config as written and read-only, never merged with a default, `-c` config,
  overrides, or kwargs, so a key it lacks falls back through `cfg.get` as it did
  when saved. It adds only a missing `fused`, as `false`.
- **`--append-to-vocabulary`** (`append_to_vocabulary`) learns a tokenizer as
  usual but keeps the tokens of another `tokenizer.yaml`'s `lookup`, all that
  `Tokenizer.read_lookup` reads: `get_lookup` keeps each of its words, however
  scant or unseen (count `0`), and numbers new words alphabetically after its
  largest token. Without it the base is `{UNK: 0}`, which gives the plain lookup.
  cotorra sizes its embeddings by `len(lookup)`, so a lookup must stay gapless; a
  cocoa-written one is, `read_lookup` refuses a base that isn't, and appending
  keeps it so.
- **Read `tokenizer.yaml` with `load_yaml`/`parse_yaml`, never a bare
  `OmegaConf.load`/`create`**: from omegaconf 2.4 those refuse over 10,000 nodes,
  and each word takes four. Tests padded by `pad_vocabulary` hold readers to it.
  The visualizer uses PyYAML's C loader instead, for speed.
- **Polars, lazy by default**: `LazyFrame`s are written with
  `sink_parquet(..., engine="streaming")` to stay memory-bounded; `--verbose`
  collects them for stats and can OOM on large data.
- **Reruns write the same files.** polars' `sort` is unstable and `group_by`
  unordered, so a sort that decides an output's order needs keys that leave ties
  only between rows identical in every column written. Only `created_dttm` in
  `tokenizer.yaml` changes between runs; row order in `meds.parquet` and
  `subject_splits.parquet` varies, as nothing reads them by position.
- **Subject splits**: `uniformly_random` ranks groups by the sha256 of each id as
  a string. Don't swap in `pl.Expr.hash`, whose values may change with polars'
  version and move subjects across splits. Cuts are `int(n * f)` on
  `fractions.Fraction(str(f))`, since floats lose subjects (`0.7 + 0.1` is
  `0.7999999999999999`); `synth.split_bounds` mirrors this, and tests pin both.
- **Collation expressions** (`filter_expr`, `with_col_expr`, `agg_expr`) are
  polars strings `eval`'d by `Collator.slightly_safer_eval`, which is **not a
  security boundary**: a config is as trusted as Python, so never run an
  untrusted one.
- **Times** are converted on load to the collation config's `default_timezone`
  (`UTC` if unset) and `default_time_unit`, and stay tz-aware; tz-naive columns
  are read as local times in that zone. Durations are tz-invariant, but
  `CLCK//HH` tokens carry the local hour, and `tokenizer.yaml` doesn't record the
  zone, so a transferred tokenizer only fits data collated in the same zone.
- **Codes** are `PREFIX//value`, the value lowercased, with whitespace and commas
  turned to `_` and runs of `_` collapsed. The tokenization config's `ordering`
  breaks ties at a timestamp: `BOS` always first, unlisted prefixes after listed
  ones (but an unlisted `TIME` first), and `EOS` always last. A new event prefix
  goes in `ordering` and gets a name under `prefixes` in `visualization.yaml`.
- **A per-token column the tokenizer writes conditionally** (as for
  `include_hours_to_end_time`) must be named in `Winnower.add_outcome_flags`'s
  `optional` list, or it rides along unsplit into past and future; the visualizer
  also reads such columns by name.
- **Winnowing thresholds are picked by presence**: the first present of
  `threshold.duration_s` (or legacy top-level `horizon_s`),
  `threshold.after_start_time_s`, and `threshold.first_occurrence` wins, so
  leaving the shipped `duration_s` takes `~threshold.duration_s`. `duration_s`
  counts from each timeline's `BOS`, `after_start_time_s` from its subject's
  `start_time`, which most demo timelines begin before.
- **The visualizer is coupled to the stages' formats**, back to release 26.6.2
  (times were naive UTC before 26.9.0; `as_written_by_26_6` tests that). It
  re-bins values from `meds.parquet` as `Tokenizer.bin_data` does and spots a
  fused bin by its uppercase `_Q<n>`, which relies on values being lowercased, so
  a change to binning, to which values bins learn from, or to code normalization
  needs the same change in `Visualizer.get_values`, `get_histograms`, and
  `FUSED_BIN`, while still matching timelines binned the old way (`get_payload`
  finds the values that releases through 26.11.2 binned `Q0` for a code without
  cut points). Pages stay self-contained (fonts and icon inlined, no external
  URLs) so that an export can be sent on. `TimelinePdf` and `VocabularyPdf` port
  `timeline.js` and `vocabulary.js`, so a change to a page's payload or drawing
  needs the matching change in its pdf.
- **cotorra reads these outputs too** (its AGENTS.md's **Inputs** lists what):
  `tokens_times.parquet`, `subject_splits.parquet`, `tokenizer.yaml`'s `lookup`
  (with `BOS` and `EOS`), the `{split}_for_inference.parquet` columns
  (`tokens_past`, `s_elapsed_past`, `<TOKEN>_past`/`_future`), and `meds.parquet`
  for its tsfresh baseline. Its tests push synthetic data through the released
  cocoa it installs, so a renamed file or column breaks it only after a release;
  change it there too.

## Conventions

- **Style**: ruff, line length 88, double quotes, LF,
  `skip-magic-trailing-comma`, lint set `E,F,I`, first-party `cocoa` and
  `cotorra`. Files open with `#!/usr/bin/env python3` and a short lowercase
  module docstring; docstrings are terse and lowercase, like the code around
  them. Markdown, YAML, and JSON go through prettier (`proseWrap: always`, width
  81, 100 for YAML, 4-space tabs in Markdown;
  [.prettierrc.toml](.prettierrc.toml)), and TOML through tombi's VS Code
  extension (`[tool.tombi]` in [pyproject.toml](pyproject.toml); `tombi format`,
  on PyPI, does the same in the repo). Prettier would merge a callout's
  `> [!TYPE] title` line into the text below, so wrap callouts in
  `<!-- prettier-ignore-start -->` and `<!-- prettier-ignore-end -->`.
- **Type hints**: hint a new function's parameters and return (`-> None` too)
  where the hints come out short, readable, and accurate; if they'd sprawl or
  need a `cast`, a `# type: ignore`, or reshaped code (no type checker runs
  here), use a simpler one like `dict[str, Any]` or none. Write `X | None` when
  the default is `None`, and `collections.abc.Sequence` for a list from a config
  (OmegaConf hands over a `ListConfig`). Annotations are evaluated at import on
  3.11, so quote forward references and skip 3.12+ names like `typing.override`.
  In `cli.py`, typer reads the annotations, so changing one changes the CLI.
- **Config changes stay backward compatible with what's on PyPI** as far as
  possible. A config that worked with a released version, and lacks a key added
  since, must work exactly as it did then; a `-c` config never picks up a new key
  from the shipped default. Anything unreleased (on a branch or an unpublished
  tag) can change freely. `pip index versions cocoa-tokenizer` lists the
  releases, `git grep <key> v<version> -- src/` shows whether one had a key, and
  `git merge-base --is-ancestor <commit> v<version>` whether it had a commit. For
  anything released:
    - read a new key with `cfg.get(key, fallback)`, where the fallback reproduces
      the previous behavior, whatever the shipped default sets; never `cfg.key`
      or `cfg["key"]`, which raise on a missing key. In a block, use
      `(cfg.get("block") or {}).get(key, fallback)`: an empty block parses to
      `None`.
    - don't rename a key, repurpose it, or change what a value means; if a key
      has to change, keep accepting the old spelling (as the winnower does
      `horizon_s`). Warn about a deprecated one with a `FutureWarning`, since
      Python hides `DeprecationWarning`.
    - fixing a key to do what its docs say isn't a break.
    - the `cfg` block saved in `tokenizer.yaml` is a config too, and copies from
      released versions outlive their code. Its readers (`from_yaml`, the
      winnower, the visualizer) must fall back to what the tokenizer did when it
      wrote the file: `to_yaml` records the resolved `fused`, so a yaml without
      it was tokenized unfused, though a config without `fused` now fuses. When a
      new key changes tokenization, record its resolved value the same way.
    - add a test showing that a config without the new key gives the old output.
- **New stages** subclass `Configurable`, set `default_file`, expose
  `save_all(verbose)`, and ship a default YAML in `src/cocoa/config/` (non-YAML
  package files need their own `package-data` globs); add both to `SHIPPED` and
  `claimed` in [tests/test_configurable.py](tests/test_configurable.py). **New
  CLI commands** go in [cli.py](src/cocoa/cli.py) as typer commands printing with
  `rich`, mirroring the existing timing and output-path messages.
- **Logging** in a stage goes through `self.logger` (the `Logger` each
  `Configurable` holds), not `print`.
- **Checks raise** (`ValueError`, `RuntimeError`), never `assert`: `python -O`
  strips asserts, and a test in
  [tests/test_configurable.py](tests/test_configurable.py) holds `src/` to it,
  outside the `__main__` self-tests.
- **Versions are CalVer** `YY.M.patch`, released as signed tags `vYY.M.patch`;
  `__version__` comes from package metadata (26.6.0 was the first on PyPI;
  `v26.4.0` and `v26.6.3` never shipped). Pushing one runs
  [publish.yml](.github/workflows/publish.yml), which publishes to PyPI and
  TestPyPI by trusted publishing (OIDC), with Sigstore attestations, only if the
  tag is `v` + `version`, points to the commit built, and is signed with
  burkh4rt's key pinned in `RELEASE_KEY`. Never build and upload by hand. PyPI
  refuses direct URL requirements (`name @ git+…`), even in extras, so keep every
  requirement to a package on PyPI.
- **Keep docs in sync with behavior**: the guide ([docs/guide/](docs/guide/),
  which documents every config key), the recipes ([docs/recipes/](docs/recipes/),
  the primary user docs, each with a `nav` entry and linking the guide
  relatively, `../guide/<page>.md`), the API pages ([docs/api/](docs/api/);
  [cli.md](docs/api/cli.md) pastes each command's
  `COLUMNS=75 cocoa <command> --help`), the README, and the shipped configs. The
  README is the PyPI description, so its links into the docs are absolute
  (`https://cocoa-tokenizer.readthedocs.io/latest/…`), and
  [docs/index.md](docs/index.md) includes its sections between
  `<!-- --8<-- [start:<name>] -->` and `[end:<name>]` markers (the build fails if
  one goes missing).
- **The docs' numbers** come from
  [docs/recipes/mimic-iv-demo.md](docs/recipes/mimic-iv-demo.md), which runs the
  shipped defaults on the `cocoa get-demo` data and names the clifpy release it
  used; the guide and the other recipes quote it or variants of it. Rerun it and
  refresh them after changing a shipped config, binning, splitting, or what
  `get-demo` derives, or raising the clifpy floor.

## Gotchas

- Never commit anything under `data-raw/` or `processed/`: real patient data
  (gitignored, and symlinked to shared storage on HPC). Nor put it in an issue, a
  pull request, or a screenshot, including the visualizer's exports of a real
  subject. `.venv/`, `dist/`, `build/`, and `site/` are generated.
- Editing a shipped `src/cocoa/config/*.yaml` changes every user's defaults;
  usually you want a separate config passed with `-c`.
- Install with pip (`uv pip` works too). The repo keeps no `uv.lock`, so don't
  run `uv lock`, `uv sync`, `uv run`, or `uv add`, which make one; `uv sync` also
  strips `.venv` of packages the lock lacks.
- `combine-datasets` doesn't refuse processed dirs whose tokenizer configs
  differ: it logs a `Configuration mismatch` diff, combines anyway, and keeps the
  first input's `tokenizer.yaml`. A dir tokenized with `--tokenizer-home` always
  differs from its source in `is_training`. A `default_timezone` or
  `default_time_unit` mismatch, which no yaml records, surfaces as a polars
  `SchemaError`.
- [zensical.toml](zensical.toml) is tombi-formatted like `pyproject.toml`
  (4-space indents). tombi sorts keys only where a schema asks, and
  `[tool.tombi.schema]` turns schemas off, so keep a table's keys alphabetical by
  hand. Zensical silently skips plugins it lacks (`git-revision-date-localized`
  until 0.1.3, the docs extra's floor), and its `.cache/` misses dependency
  upgrades: run `zensical build --clean` after one.
- `llmstxt` (in [zensical.toml](zensical.toml)) writes `llms.txt`,
  `llms-full.txt`, and the markdown that each page's copy button copies, only for
  the pages its `sections` name. So a new page goes there too, where it sits in
  `nav`: each section's closing glob adds a page left out, but at the section's
  end. The sections keep the nav's order, not alphabetical. Read the Docs builds
  with `--strict`, so a broken link or anchor, or a section entry for a page that
  doesn't exist, fails it, a pull request's preview included.
- [docs/index.md](docs/index.md) wraps the README's `intro` in a `.hero` whose
  title, badges paragraph, and tagline blockquote
  [extra.css](docs/stylesheets/extra.css) centers, so keep them in that order.
  The stylesheet paints the `modern` theme in UChicago colors and hides every
  page's table of contents. cotorra's docs share the stylesheet, overrides,
  social card layout, and theme settings, so a change to how one site looks goes
  to the other too.
- Link previews (Slack and the like) show each page's social card, which the
  `social` plugin draws from [layouts/cocoa.yml](layouts/cocoa.yml) in
  Montserrat, fetched from Google Fonts on a cold cache. The card's `og:image`
  and `og:url`, like each page's canonical link, hang off `site_url`, which needs
  a version's path (the bare domain 404s), so
  [.readthedocs.yaml](.readthedocs.yaml) writes in `READTHEDOCS_CANONICAL_URL`
  before building. A layout must end in `.yml`; a missing one only warns. Card
  text wraps only at spaces and cuts off a word too wide for it, so look at
  `site/assets/images/social/` after adding a long nav title. The favicon is a
  PNG because Slack's image proxy refuses SVGs. Slack appears to show a card in
  full only given a `twitter:card` written with `name=`, not the `property=` the
  plugin writes, so [overrides/main.html](overrides/main.html) adds one; without
  it Slack shows a square crop of the card. Each page's front-matter
  `description:` (a sentence of at most 160 characters, without `: `, as YAML
  reads that as a key) is its search snippet and preview text, so give a new page
  one; the home page takes `site_description`.
