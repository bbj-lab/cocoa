---
description:
    Grow one vocabulary across several datasets with --append-to-vocabulary, so
    that all of them share its tokens and its size while each keeps its own bins.
---

# Aggregated vocabulary: grow one vocabulary across several datasets, so that all share its tokens and its size

Models trained on different datasets can be averaged together, as in federated
learning with [coreopsis](https://github.com/bbj-lab/coreopsis), or carried from
one dataset to another, only if each token stands for the same word in every
dataset and every dataset has the same number of words:
[cotorra](https://github.com/bbj-lab/cotorra) sizes a model's vocabulary by the
number of words in the `lookup` of `tokenizer.yaml`. The
[tokenizer transfer recipe](tokenizer-transfer.md) gets there by applying one
dataset's tokenizer to the others, and a word that only the others have then
tokenizes as `UNK`. In this example, `--append-to-vocabulary` instead grows one
vocabulary across all the datasets: each in turn keeps every word so far at its
token and adds the words new to its own training split. A second pass then
tokenizes every dataset against the finished vocabulary, so that all of them end
with it. Each dataset keeps bins of its own, learned on its own training split.

As in that recipe, the datasets are the [MIMIC-IV demo](mimic-iv-demo.md)'s
earlier and later patients, standing in for two hospitals. The commands run from
the demo's working directory, once steps 0 and 1 of the transfer recipe have
split the demo in two and collated each half; tokenizing the halves here writes
over what its later steps wrote. Tokenize every dataset with the same config,
since words match only as spelled (see
[Appending to a vocabulary](../guide/tokenization.md#appending-to-a-vocabulary)).

1. Learn a tokenizer on one of the datasets:

    ```sh
    cocoa tokenize \
      --processed-data-home processed/demo-2011-2013
    ```

    As in the transfer recipe, it learns 984 tokens from the 87 hospitalizations
    of the earlier patients' training split.

2. Append each of the other datasets in turn to the vocabulary that the one
   before it ended with, and then copy out the last one's, which has every
   dataset's words. Here the loop has only the later patients to go through; list
   all the other datasets there:

    ```sh
    vocab=processed/demo-2011-2013/tokenizer.yaml
    for ds in demo-2014-2016; do
        cocoa tokenize \
          --processed-data-home processed/$ds \
          --append-to-vocabulary $vocab
        vocab=processed/$ds/tokenizer.yaml
    done
    cp $vocab processed/demo-vocabulary.yaml
    ```

    For the later patients, it reports `Vocabulary size: 1147 tokens, 163 new`.
    Each of the earlier patients' 984 words keeps its token, and the 163 words
    that the later patients' training split has and the earlier patients' lacks
    take the tokens 984 to 1,146, in alphabetical order. Among them are the
    ventilator mode `RESP//pressure_control` and the infusion
    `MED-CTS//octreotide`, in the binned words `MED-CTS//octreotide_Q4` to `_Q9`,
    which the transfer recipe's tokenizer could only tokenize as `UNK`. So none
    of the later patients' 127,066 training tokens is `UNK`, and 100 of their
    170,506 tokens in all are, against 581 under transfer: words that neither
    training split has, in the tuning and held-out splits.

    Any dataset can go first, and the rest can follow in any order. The order
    decides which token each word gets, but not which words the finished
    vocabulary has, nor how many: starting from the later patients, whose
    tokenizer has 1,046 words, and appending the earlier ones, who add 101, gives
    the same 1,147 words, but only 14 of them at the same tokens.

3. The datasets' vocabularies now differ in size, since each `tokenizer.yaml` has
   the vocabulary as it stood after its dataset's turn: 984 words for the earlier
   patients and 1,147 for the later ones. With more datasets, every one but the
   last would fall short. So tokenize every dataset once more, appending to the
   finished vocabulary:

    ```sh
    for ds in demo-2011-2013 demo-2014-2016; do
        cocoa tokenize \
          --processed-data-home processed/$ds \
          --append-to-vocabulary processed/demo-vocabulary.yaml
    done
    ```

    Each run reports `Vocabulary size: 1147 tokens, 0 new`, and that `0 new` is
    the check: every word of the vocabulary keeps its token and none is added, so
    each dataset's `lookup` is now the finished vocabulary itself. None is new
    because each dataset relearns, from the same training split and config, the
    bins and words it learned in its turn, all of which the vocabulary has. A
    dataset that reports new words here was tokenized differently in step 2, with
    another config or other data, and would end with more words than the others;
    redo steps 2 and 3. Unlike step 2's, these runs don't depend on one another,
    so they can run in parallel; the copy made in step 2 lets them, since the
    last dataset's run rewrites the `tokenizer.yaml` that the vocabulary came
    from.

    Only the earlier patients' tokens change. Their `lookup` grows from 984 words
    to 1,147, the 163 that their training split lacks counted `0`, and 18 of
    their tuning and held-out tokens that were `UNK`, in five timelines, are now
    words that the later patients' training split taught, 13 of them
    `RESP//other`. Their training tokens and bins stay as they were. The later
    patients' tokens don't change at all: the last dataset of step 2 already has
    the finished vocabulary, so the loop could leave it out.

4. Proceed as usual:

    ```sh
    cocoa winnow \
      --processed-data-home processed/demo-2011-2013

    cocoa winnow \
      --processed-data-home processed/demo-2014-2016
    ```

    A model that cotorra trains on either half now has the same number of words
    as one trained on the other, each word at the same token.

5. To work with both halves as one dataset, combine them:

    ```sh
    cocoa combine-datasets \
      processed/demo-2011-2013 processed/demo-2014-2016 \
      --output-data-dir processed/demo-combined
    ```

    As in the transfer recipe, this writes 310 hospitalizations, 201 training, 27
    tuning, and 82 held-out, and the 280 that winnowing keeps. It warns of a
    `Configuration mismatch` between the two `tokenizer.yaml` files, here in
    `bins` and `counts`: the halves share their `lookup` and config, but each
    bins and counts its own training split. The combined directory gets the
    earlier patients' `tokenizer.yaml`, bins and counts included, so draw a later
    patient's timeline from `processed/demo-2014-2016`: `cocoa visualize` matches
    each value to its token by binning it with the `tokenizer.yaml` beside it,
    and in the combined directory those are the earlier patients' cut points.

A few more things to know:

- A binned word stands for the same quantile in every dataset, not the same
  values. `VTL//heart_rate_Q3`, the fourth decile, holds heart rates of 83 to 86
  among the earlier patients but of 75 to 79 among the later ones, and only 9 of
  the 115 codes that both halves bin have the same cut points. Bins can differ in
  the words they give, too: on a scale with few values, ties merge deciles, and
  differently in each dataset. A Braden activity score of 1 is
  `ASMT//braden_activity_Q7` among the earlier patients and `_Q6` among the later
  ones, and such words make up 98 of the 163 that step 2 adds. For a word to
  stand for the same values everywhere, apply one dataset's tokenizer to the
  others with `--tokenizer-home`, as in the transfer recipe, and take `UNK` for
  the words that only the others have.
- `min_training_ct` counts each dataset's words in its own training split, never
  across datasets: a word joins the vocabulary once some dataset's training split
  has it often enough, and then keeps its token in every dataset, however rarely
  the others have it. With `min_training_ct=5`, the halves learn 793 words and
  then 123 more, 916 in all, and step 3 again adds none.
- Only the `lookup` of an appended `tokenizer.yaml` is read, so where the
  datasets sit at different sites, a site can pass on its lookup alone, without
  its words' counts or its bins' cut points. To write it out, run this with the
  Python that cocoa is installed in, which has PyYAML:

    ```sh
    python - processed/demo-2014-2016/tokenizer.yaml lookup.yaml <<'EOF'
    import sys, yaml
    lookup = yaml.safe_load(open(sys.argv[1]))["lookup"]
    yaml.safe_dump({"lookup": lookup}, open(sys.argv[2], "w"), sort_keys=False)
    EOF
    ```

    Appending to `lookup.yaml` gives just what appending to the whole file does.
    It still lists every word of the site's training split, however rare, unless
    `min_training_ct` prunes the scant ones.

- A dataset that comes later appends to the finished vocabulary as in step 2, and
  then every dataset is tokenized again against the vocabulary that gives, as in
  step 3. Each word keeps its token, but the vocabulary grows, and with it the
  size of a model trained on it.
