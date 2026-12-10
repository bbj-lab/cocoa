---
description:
    Learn a tokenizer on one dataset and apply it to another, here the MIMIC-IV
    demo's earlier and later patients, as you might for newer data or another
    hospital.
---

# Tokenizer transfer: learn a tokenizer on one dataset and then apply it to a second dataset

In this example, we'll split the [MIMIC-IV demo](mimic-iv-demo.md) in two by when
its patients were treated, learn a tokenizer on the earlier patients, and apply
it to the later ones, as you might apply a model to data newer than any it was
trained on. The second dataset could just as well come from another hospital. The
commands run from the demo's working directory, once its step 1 has written the
CLIF tables.

0. Split the CLIF tables in two. MIMIC-IV shifts each patient's dates by its own
   amount, but the `anchor_year_group` of its `patients` table places each
   patient's care, roughly, in a span of three real years: 2011–2013 for 43 of
   the demo's patients, and 2014–2016 for the other 57. The CLIF tables leave
   `anchor_year_group` out, so download the demo's `patients` table from
   PhysioNet, along with a script from a branch of the
   [CLIF-MIMIC ETL](https://github.com/bbj-lab/CLIF-MIMIC),
   [`split_by_years.py`](https://github.com/bbj-lab/CLIF-MIMIC/blob/demo/scripts/split_by_years.py),
   which writes each group's rows of every table to a directory of its own next
   to the demo's, `data-raw/demo-2011-2013` and `data-raw/demo-2014-2016`. Run it
   with the Python that cocoa is installed in, which has polars:

    ```sh
    curl -fLO https://physionet.org/files/mimic-iv-demo/2.2/hosp/patients.csv.gz
    curl -fLO https://raw.githubusercontent.com/bbj-lab/CLIF-MIMIC/demo/scripts/split_by_years.py
    python split_by_years.py data-raw/demo patients.csv.gz
    ```

    The earlier patients have 161 of the demo's hospitalizations, and the
    later 149.

1. Run collation on each dataset separately with the same config. Keeping
   `default_timezone` the same across both matters if you tokenize with clock
   tokens, since `CLCK//HH` refers to an hour of the local day in that zone and
   the learned vocabulary carries no record of it:

    ```sh
    cocoa collate \
        --raw-data-home data-raw/demo-2011-2013 \
        --processed-data-home processed/demo-2011-2013 \
        --verbose

    cocoa collate \
        --raw-data-home data-raw/demo-2014-2016 \
        --processed-data-home processed/demo-2014-2016 \
        --verbose
    ```

2. Learn a tokenizer on the first dataset:

    ```sh
    cocoa tokenize \
      --processed-data-home processed/demo-2011-2013
    ```

    It learns 984 tokens from the 87 hospitalizations of the earlier patients'
    training split.

3. Supply the `--tokenizer-home` argument to the `tokenize` command to load the
   previously learned tokenizer (with fixed vocabulary and binning cutpoints):

    ```sh
    cocoa tokenize \
      --tokenizer-home processed/demo-2011-2013/tokenizer.yaml \
      --processed-data-home processed/demo-2014-2016 \
      --verbose
    ```

    The tokenizer's saved config is used as written, so it tokenizes the later
    patients exactly as it did the earlier ones; a `-c` config or overrides
    passed alongside `--tokenizer-home` don't apply. The vocabulary arrives
    frozen too, so the later patients' own word frequencies never enter into it:
    `min_training_ct` was applied once, to the earlier patients' training split,
    and is not reconsidered here. A code that is common in the later data but was
    too rare in the earlier data to be learned tokenizes to `UNK`, the same as a
    code the earlier data never saw at all. The `counts` in `tokenizer.yaml`
    likewise stay as the earlier data recorded them. Here 581 of the later
    timelines' 170,506 tokens, about 0.3%, are `UNK`, most of them codes that no
    earlier training hospitalization had, such as the infusion
    `MED-CTS//octreotide` and the ventilator mode `RESP//pressure_control`. A
    code the earlier training split had only without a value, such as the
    antibiotic dose `MED-INT//azithromycin`, has no bins, so its values in the
    later data tokenize as that bare code, not as `UNK`.

    To give such codes tokens of their own while every earlier word keeps its
    token, pass `--append-to-vocabulary` in place of `--tokenizer-home` (see
    [Appending to a vocabulary](../guide/tokenization.md#appending-to-a-vocabulary)).
    That learns the later patients a tokenizer of their own, bins included, so
    the two halves no longer tokenize alike, as step 5 needs. The
    [aggregated vocabulary recipe](aggregated-vocabulary.md) takes that route,
    and then gives both halves the vocabulary it ends with.

4. Proceed as usual:

    ```sh
    cocoa winnow \
      --processed-data-home processed/demo-2011-2013 \
      --verbose

    cocoa winnow \
      --processed-data-home processed/demo-2014-2016
    ```

5. To work with both halves as one dataset, combine them; their tokens mean the
   same thing, since both come from the earlier patients' tokenizer:

    ```sh
    cocoa combine-datasets \
      processed/demo-2011-2013 processed/demo-2014-2016 \
      --output-data-dir processed/demo-combined
    ```

    This writes the events, splits, and timelines of all 310 hospitalizations,
    and the winnowed frames of the 280 that winnowing keeps, to
    `processed/demo-combined`, with the earlier patients' `tokenizer.yaml`. Each
    hospitalization keeps the split it was given, so the combined dataset has 201
    training, 27 tuning, and 82 held-out hospitalizations, not the 208, 39, and
    63 of the demo collated whole. It warns of a `Configuration mismatch` between
    the two `tokenizer.yaml` files, in `is_training` alone, since the later
    patients were tokenized by a frozen copy; any other key would mean the halves
    were tokenized differently.
