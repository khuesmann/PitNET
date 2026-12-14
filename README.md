# PitNET grading from H&E slides

Code for predicting the proliferation class (Trouillas grade b against a) of pituitary
neuroendocrine tumors from routine H&E whole-slide images, built on frozen foundation models.
Nothing large is trained. You bring slides and a label sheet, and you train and evaluate on your
own cohort. No trained model is shipped.

## Which part do you need?

**Part II, the mean-embedding model, is the one to use for prediction.** Every tissue tile is
classified zero-shot by three pathology foundation models (CONCH v1, KEEP and MUSK), each comparing
the tile with text descriptions of the tissue classes, and a majority vote decides: a tile counts as
tumor when at least two of the three call it so. A slide becomes the mean UNI2 embedding of its
tumor tiles (all tiles if fewer than 64 are tumor), and a logistic regression (one neuron, 1537
parameters) turns that into a probability. None of the four foundation models is trained or
fine-tuned. Step m6 explains individual tiles with Grad-CAM.

**Part I, the attention model,** trains a gated-attention head over all tiles and draws heatmaps of
how each tile pushes the decision. We used it to understand where on the slide the information
sits, and its findings set the design of Part II: the decision is spread over the whole slide, a
single tile carries little, and the information sits in the tumor tiles.

On our cohort (174 patients, 50 grade b, five-fold cross-validation, 15 repetitions):

| model | held-out AUC |
|---|---|
| Part I, attention head on all tiles | 0.70 |
| Part II classifier on the mean of all tiles | 0.75 |
| same, mean of as many randomly drawn tiles as the slide has tumor tiles | 0.76 |
| Part II, mean of the tumor tiles (the model) | 0.80 (0.78 on 15 further splits not used to choose it) |

The step from 0.75 to 0.80 comes from choosing the tumor tiles, not from averaging fewer tiles,
and other linear classifiers on the same input (linear SVM, ridge) give the same result.
Invasion (grade 2 against 1) was not predictable with either model (AUC 0.53 to 0.57).
These numbers come from our published features. Run from the raw slides with the code in this
repository, which keeps every tissue tile, Part II gives 0.776 on the same 174 patients (section
II.5).

The project layout and step 1 (tiling) are shared by both parts and described in Part I.

---

# Part I. The attention model and its heatmaps

Seven scripts that take whole-slide H&E images and a spreadsheet of labels and produce, in order:
tiles, frozen UNI2 features, CONCH tissue labels, a cross-validated attention head, the two
per-tile numbers the heatmaps are drawn from, the table of values the reports quote, and the
heatmaps themselves.

Nothing in Part I is trained except the attention head, which has about 0.5 M parameters.
The two large models are used frozen and are never fine-tuned.

## 1. What you have to provide

A project folder holds any number of **experiments**, each one a named set of patients that is
tiled, trained and reported on its own:

    myproject/
      wsi/<experiment>/<patient>.svs        the slides
      labels/<experiment>.csv               one spreadsheet per experiment
      tiles/<experiment>/<patient>/*.png    written by step 1, or brought by you
      work/<experiment>/...                 everything the pipeline derives
      results/<experiment>/                 report.txt, report.json and maps/

Every step takes `--root myproject` and `--experiment <name>`, or `-e` for short. With one
experiment in the project you can leave the flag out; `-e all` runs all of them. So two
questions on the same slides, or two cohorts, live side by side and never overwrite each other:

    myproject/wsi/proliferation/...        labels/proliferation.csv
    myproject/wsi/invasion/...             labels/invasion.csv

**`wsi/<experiment>/`** holds the slides, one file per patient. Readable file types are the ones
OpenSlide understands: `.svs .ndpi .tif .tiff .mrxs .scn .bif`. The file name without its
extension is the patient key, so `n71722.svs` is the patient `n71722` and belongs to the row
`n71722` of the spreadsheet. One slide per patient: the analysis treats a slide and a patient as
the same unit.

**`tiles/<experiment>/<patient>/`** is where step 1 puts the tiles. You can also fill it yourself
and skip step 1 entirely — see section 7. A patient who has tiles but no slide is fine; a patient
who has neither is simply not in the experiment.

**`labels/`** holds one `.xlsx`, `.xls`, `.csv` or `.tsv` file per experiment, named after it
(`labels/proliferation.csv`). If the project has only one spreadsheet in `labels/`, every
experiment uses it. One row per patient and at least these two columns:

| column | accepted names | contents |
|---|---|---|
| slide | `slide`, `filename`, `file`, `case` | the patient key, with or without a file extension |
| label | `proliferative`, `label`, `target`, `y` | `1` or `0` |

Case and surrounding spaces do not matter, and `yes/no`, `true/false`, `high/low` are read as
`1/0`. A slide that has no row is skipped with a message; a row whose label cannot be read stops
the run rather than being guessed at.

The label used here is the proliferative one: `1` for a case at or above the Ki-67 threshold your
institution applies, `0` below it. Any other binary patient-level label works the same way — the
scripts never look at what it means.

## 2. Installing it, and the two published models

Both are gated on Hugging Face and both need you to accept their licence with your own account:

* **UNI2-h** — <https://huggingface.co/MahmoodLab/UNI2-h>, the tile encoder (step 2)
* **CONCH** — <https://huggingface.co/MahmoodLab/CONCH>, the vision–language model that labels
  the tissue (step 3)

Then log in once, `huggingface-cli login`, or set `HF_TOKEN` in the environment. Set `HF_HOME`
to point at a big disk if you want the weights cached somewhere other than `~/.cache`.

Python 3.10 to 3.12. One command installs everything, CONCH and MUSK from their repositories at
fixed commits:

    python -m venv venv && . venv/bin/activate
    pip install -r requirements.txt

Every version in `requirements.txt` is pinned, see II.5 for why. `requirements-lock.txt` lists
every package of the install we tested, dependencies included, for an identical environment.

## 3. A worked run, start to finish

Sixty slides, one spreadsheet, and the question whether a case is proliferative.

**Lay the project out.** The folder names carry all the bookkeeping, so there is nothing to
configure.

    mkdir -p myproject/wsi/proliferation myproject/labels
    cp /somewhere/*.svs myproject/wsi/proliferation/

The file name without its extension is the patient key, so `n71722.svs` is the patient `n71722`.
Write the spreadsheet against those keys:

    $ cat myproject/labels/proliferation.csv
    slide,proliferative
    n71722,1
    n384019,0
    n392824,0
    ...

**Try the tissue filter on two slides before committing to sixty.** Make a throwaway experiment
out of two of them and keep what the filter throws away:

    mkdir -p myproject/wsi/check
    cp myproject/wsi/proliferation/n71722.svs myproject/wsi/check/
    cp myproject/wsi/proliferation/n384019.svs myproject/wsi/check/
    python pipeline/step1_tile.py --root myproject -e check --keep-rejected

Then look at `myproject/tiles/check/n71722/` against `.../n71722/rejected/`. Everything with
tissue on it should be in the first folder and nothing but glass in the second. If your staining
is darker or fainter than ours, adjust the four constants named in section 4 and run again. When
it looks right, delete `myproject/wsi/check` and `myproject/tiles/check`.

**Cut the tiles.** One process per slide, so give it as many workers as you have cores to spare:

    python pipeline/step1_tile.py --root myproject -e proliferation --workers 4
      n256021: kept 2124 of 57344 tiles
      n376222: kept 21751 of 135168 tiles
      ...

**Embed them.** This is the long step and the one that wants a GPU:

    python pipeline/step2_embed.py --root myproject -e proliferation
      n256021: 2124 tiles embedded
      ...

**Label the tissue.** Optional, and the only step that needs CONCH:

    python pipeline/step3_label.py --root myproject -e proliferation
      n256021: 2124 tiles, 41 % called tumor
      ...

**Train the head, score every patient, write the report and the maps:**

    python pipeline/step4_train.py  --root myproject -e proliferation
    python pipeline/step5_scores.py --root myproject -e proliferation
    python pipeline/step6_report.py --root myproject -e proliferation
    python pipeline/step7_maps.py   --root myproject -e proliferation

**Read the result.** `myproject/results/proliferation/report.txt` looks like this — these are our
own 174 patients:

    patients 174, of them proliferative 50
    1  patient-level AUC of the head                   0.700 [0.61, 0.78]
    2  share of tumor tiles                            37.1 % [33.7, 40.6]
    2  share of the attention                          42.9 % [38.7, 47.0]
    2  difference, per patient                          5.7 % [3.1, 8.2]
    2  baseline, same number of tiles drawn at random  37.1 % [36.5, 37.7], draws reaching the observed value 0.0 %
    2  patients whose tumor tiles get more than their share 61 %
    3  heaviest tenth of the tiles, median share of the patient score 64 %
    4  patients with at least 20 tiles of each kind: 171
    4  AUC, tumor tiles alone                        0.708 [0.63, 0.79]
    4  AUC, the rest alone                           0.610 [0.52, 0.70]
    4  correlation of the two averages                 0.764
    5  AUC, tumor tiles, adjusted                    0.679 [0.59, 0.77]
    5  AUC, the rest, adjusted                       0.462 [0.36, 0.56]
    5  same, without fitting anything (tertiles)  0.672 and 0.473
    6  log-likelihood  none -103.33  rest -100.42  tumor -95.05  both -94.54
    6  tumor mean   coef +0.930  se 0.284  OR 2.53  LR 11.76  p 0.0006
    6  rest mean    coef -0.273  se 0.274  OR 0.76  LR  1.01  p 0.3148

and the maps are next to it in `myproject/results/proliferation/maps/`, two per patient.
Section 5 says what each line and each map means.

**Or run the whole thing in one go**, once you trust the filter:

    ./run_all.sh /path/to/myproject proliferation

Every step skips what it has already done, so this is also how you resume after a crash, and how
you add ten more slides later: drop them in `wsi/proliferation/`, add their rows to the
spreadsheet, and run it again. Only the new slides are tiled and embedded, but the head is
retrained and the report rewritten, because both depend on the whole cohort.

### A second question on the same slides

Neither the tiles nor the UNI2 features depend on the label, so the second experiment should
share them rather than cut and embed everything twice. Steps 4 onward are the ones that are
specific to the label:

    cp /somewhere/invasion.csv myproject/labels/invasion.csv
    ln -s proliferation myproject/tiles/invasion                     # same tiles
    mkdir -p myproject/work/invasion
    ln -s ../proliferation/embeddings myproject/work/invasion/embeddings
    ln -s ../proliferation/conch      myproject/work/invasion/conch
    ln -s proliferation myproject/wsi/invasion                       # so step 7 finds the slides

    python pipeline/step4_train.py  --root myproject -e invasion
    python pipeline/step5_scores.py --root myproject -e invasion
    python pipeline/step6_report.py --root myproject -e invasion
    python pipeline/step7_maps.py   --root myproject -e invasion

Each symlink is written relative to the folder it sits in. `work/invasion/folds`,
`work/invasion/scores` and `results/invasion/` are then the only things written separately, and
the two experiments never touch each other's results.

`-e all` runs every experiment in the project, and with only one experiment present the flag can
be left out entirely.

### If you have no access to CONCH

Skip step 3. The tiles then carry no tissue label, step 6 prints the patient AUC and the
concentration of the decision and says which sections it left out, and step 7 draws both maps as
usual. Everything that compares tumor with the rest of the slide needs those labels.

### If you already have tiles

Skip step 1 and put them where step 2 looks; see section 7.

## 4. Running it step by step

    ./run_all.sh /path/to/myproject                  # every experiment
    ./run_all.sh /path/to/myproject proliferation    # just this one

or one step at a time, which is what you want the first time. Paths below are relative to the
project and leave out the `<experiment>` level every one of them carries:

| step | what it does | reads | writes |
|---|---|---|---|
| `step1_tile.py`   | cuts each slide into 256 px tiles and keeps the stained ones | `wsi/` | `tiles/<patient>/{x}_{y}.png` |
| `step2_embed.py`  | 1536-D UNI2 features, frozen | `tiles/` | `work/embeddings/<patient>.npz` |
| `step3_label.py`  | CONCH tissue label per tile, zero-shot | `tiles/` | `work/conch/<patient>.npz` |
| `step4_train.py`  | the attention head, five-fold cross-validation | `work/embeddings/` | `work/folds/`, `predictions.csv` |
| `step5_scores.py` | attention weight and single-tile score per tile | `work/folds/` | `work/scores/<patient>.npz` |
| `step6_report.py` | every number the reports quote | `work/scores/` | `results/report.txt`, `report.json` |
| `step7_maps.py`   | the two heatmaps per patient | `work/scores/`, `wsi/` | `results/maps/<patient>_*.png` |

Steps 1 and 3 are optional: skip step 1 if you bring your own tiles, and skip step 3 if you have
no access to CONCH. Without step 3 the tiles carry no tissue label, step 6 leaves out everything
that compares tumor with the rest of the slide, and step 7 draws its maps as usual.

Every step skips work it has already done, so a run that dies at slide 90 of 174 picks up at 90.
Steps 2 and 3 want a GPU; the rest is comfortable on a laptop.

What it costs, measured on eight 40x slides (32768 px wide, 0.25 um/px) with four tiling workers
and one RTX 2060 SUPER:

| | |
|---|---|
| step 1 | about 3 minutes per slide, 4 slides at a time; 85 000 tiles from 8 slides took 22 minutes (measured before the pre-screen, which makes it 2 to 6 times faster) |
| step 1, disk | 1.2 GB per slide on average, so budget 1 GB per slide and keep the tiles until step 3 is done |
| step 2 | about 20 tiles per second, so a slide of 5000 tiles takes 4 minutes and one of 45 000 takes 40 |
| step 4 | 20 minutes for five folds over 174 patients, on the CPU |
| steps 5, 6 and 7 | seconds, a minute, and a second or two per map |

A cohort the size of ours, 174 slides, is therefore a day of tiling and embedding on one machine,
or an afternoon if you give step 1 more workers and step 2 a larger GPU.

### Step 1, the tissue filter

The grid and the filter run in the same pass: a tile is cut, tested, and only written if it
passes, so the blank glass around the section never reaches the disk. The test is fixed and
learns nothing (`common.is_tissue`): a tile is kept when at least 60 % of its pixels are coloured
enough (HSV saturation above 0.13) and dark enough (below 235), and when the tile as a whole is
not flat (gray standard deviation above 6). On H&E that keeps the pink and purple squares and
drops white glass, air bubbles and the pale halo at the edge of the section.

Most of a slide is glass, and decoding it at full resolution used to be most of step 1's time. A
coarse pre-screen now looks at the smallest pyramid level of the slide first, with a looser form of
the same pixel rule and a safety margin, and only grid squares that may hold tissue are read at full
resolution and tested as above. The pre-screen can only skip squares, never admit one. On five of our
slides it kept exactly the same tiles as a full pass (1608 to 5193 per slide, not one missing or
added), read 10 to 29 % of the grid squares and made step 1 2.3 to 5.6 times faster (17.5 against
5.3 minutes for the five). `--no-prescreen` switches it off.

The four constants are `TISSUE_FRAC`, `SAT_MIN`, `VAL_MAX` and `STD_MIN` at the top of
`pipeline/common.py`. To see what they do to your own staining, run step 1 with

    python pipeline/step1_tile.py --root /path/to/myproject -e check --keep-rejected

which also writes what it threw away to `tiles/<experiment>/<patient>/rejected/`. Section 3 walks
through that check on two slides. After changing a constant, delete
`tiles/<experiment>/` and run step 1 again — it skips any patient whose folder already holds a
`done.json`.

### Step 3, the tissue labels

CONCH is asked, for each tile, which of six descriptions fits best: adenoma, normal pituitary,
blood, stroma, necrosis, artefact. Each class is described by several sentences and each sentence
is wrapped in several templates; the embeddings are averaged before the comparison, which is more
stable than a single prompt. The wording is in `step3_label.py` and can be changed there — it is
the one place in the pipeline where a decision about tissue type is made in plain language.

These labels carry no supervision. They never enter the training of the head; they are used
afterwards, to ask where the head's attention went.

## 5. What comes out

`results/report.txt` (and the same values in `report.json`) holds, with 95 % bootstrap intervals
over patients:

1. the patient-level AUC of the head, pooled over the folds' held-out patients
2. the share of tiles CONCH labelled tumor, the share of the attention those tiles receive, the
   difference computed within each patient, and the baseline from drawing the same number of
   tiles at random from the same patient
3. how much of a patient's score the heaviest tenth of their tiles contributes
4. the two per-patient averages — the mean single-tile score over the tumor tiles and over the
   remainder — each one's AUC on its own, and their correlation
5. the same two AUCs after partialling out the other average, plus a version stratified into
   tertiles, which fits nothing and so cannot be an artefact of the straight line
6. the logistic regression on both averages: coefficients, standard errors, odds ratios, and a
   likelihood-ratio test per term

Every patient scored in steps 4–6 was held out from the fold whose head scored them, so no number
in the report comes from a patient the head saw during training.

### The maps

`step7_maps.py` writes two PNGs per patient into `results/<experiment>/maps/`:

* `<patient>_score.png` — every tile colored by its single-tile score, blue where the tile argues
  non-proliferative and red where it argues proliferative. This is the map the reports show.
* `<patient>_attention.png` — every tile colored by the rank of its attention weight, pale where
  the head looked least and dark where it looked most.

They answer different questions. The score map says which way a tile argues; the attention map
says how much the head let it count. Read the second one with the measurement in section 5 in
hand: on our cohort the tiles CONCH called tumor drew 42.9 % of the attention against a tissue
share of 37.1 %, so a bright region is only slightly more often tumor than the slide at large. It
is where the head looked, not a region the model has identified as anything.

`--px-per-tile` sets the resolution (6 by default, 4 for a whole 45 000-tile slide, 12 for a
figure), `--score-range` where the color saturates, `--patients a,b` restricts the list, and
`--no-slide` draws on white even when the slide is there.

`work/scores/<patient>.npz` holds the per-tile arrays if you want to draw the maps yourself:
`coords` (the tile's x and y in level-0 pixels), `a` (the attention weight, summing to one over a
patient), `s` (the single-tile score, positive toward proliferative), `conch` (the class index)
and `patient_score`. A `conch` of -1 means step 3 was not run.

## 6. Settings you may want to change

Everything worth touching is a constant at the top of `common.py` or a command-line flag:

* `TILE_PX` — 256 px at level 0. Larger tiles see more context and cost fewer of them; the
  encoder crops 224 px from the centre either way.
* `--bag-size` in step 4 — how many tiles are sampled per patient per training step. It bounds
  memory, not the analysis: scoring always uses all of a patient's tiles.
* `--folds`, `--seed` — the cross-validation. The folds are stratified on the label.
* `--reps` in step 6 — bootstrap resamples, 2000 by default.
* `--min-tiles` in step 6 — a patient needs at least this many tiles of each kind before the two
  averages are formed for them, 20 by default.
* `--px-per-tile` in step 7 — how many pixels one tile becomes on the map, 6 by default.

## 7. If you are starting from tiles you already have

Skip step 1 and lay your tiles out the way step 2 expects:

    myproject/tiles/<experiment>/<patient>/{x}_{y}.png

where `x` and `y` are the tile's top-left corner in level-0 pixels. The coordinates are used only
to place a tile on the map, so any consistent grid works, and 256 px tiles are assumed. Add
`labels/<experiment>.csv` with a row per patient and start at step 2. A slide in
`wsi/<experiment>/` is then optional: with it, step 7 lays the maps over the slide; without it,
the maps are drawn on white.

## 8. Citing the models

* Ilse, Tomczak, Welling (2018), attention-based deep multiple instance learning
* Lu et al. (2021), CLAM, data-efficient weakly supervised classification
* Chen et al. (2024), UNI, a general-purpose foundation model for pathology
* Lu et al. (2024), CONCH, a visual–language foundation model for pathology

---

# Part II. The mean-embedding model: train on your cohort, score new slides

A second, simpler model that classified our cohort better than the attention head (held-out AUC
0.80 against 0.70 on the same 174 patients). It needs no GPU training at all:

1. every tissue tile is labelled zero-shot by three vision–language models, CONCH v1, KEEP and
   MUSK, against text descriptions of the tissue classes you expect on your slides
2. a tile counts as tumor when at least two of the three call it so
3. the slide becomes one 1536-D vector, the mean UNI2 embedding of its tumor tiles at 0.50 µm per
   pixel (all tiles if fewer than 64 are tumor)
4. a logistic regression with an L2 penalty turns that vector into a probability

No model is shipped. You train on your own labelled slides (step m4), score new ones (step m5),
which writes one plain-text report per slide, and explain single tiles with Grad-CAM (step m6).

## II.1 What you need

* the project layout of section 1: `wsi/<experiment>/`, `labels/<experiment>.csv`
* the slides themselves, not only tiles: the 0.50 µm/px embedding reads a window around each tile
* a GPU for steps m2 and m3, a CPU is enough for m4 and m5
* a Hugging Face account that has accepted the terms of all four models, and its token:

| model | repository | used for |
|---|---|---|
| UNI2-h | `MahmoodLab/UNI2-h` | the tile embeddings (step m2) |
| CONCH v1 | `MahmoodLab/conch` | tissue labels (step m3) |
| KEEP | `Astaxanthin/KEEP` | tissue labels (step m3) |
| MUSK | `xiangjx/musk` | tissue labels (step m3) |

Pass the token as `--hf-token` or in `HF_TOKEN`. It is used for the downloads and never written
to disk by these scripts. Each step checks access to the models it needs before it starts, so a
missing licence acceptance fails in the first second and names the model. The weights, several
GB, are cached in `HF_HOME`; after the first run `HF_HUB_OFFLINE=1` works.

Licences: UNI2-h, CONCH and MUSK are released for non-commercial academic use (CC-BY-NC-ND 4.0).
Whoever runs this pipeline accepts those terms on the model pages.

    pip install -r requirements.txt     # section 2; brings CONCH, KEEP's and MUSK's dependencies

## II.2 The prompts: describe your tissue

The tissue labels come from text, so the text decides what counts as tumor. It lives in
`<project>/prompts.csv`, one row per description:

    class,description,tumor
    adenoma,pituitary adenoma,yes
    adenoma,uniform round tumor cells with stippled salt-and-pepper chromatin,yes
    blood,hemorrhage,no
    necrosis,coagulative necrosis,no
    ...

If the file does not exist, step m3 writes our own pituitary table there, 22 descriptions in six
classes, as a worked example to edit. Every description is put into five templates ("an H&E image
of …"), every prompt is embedded and scaled to length one, and the prompts of a class are
averaged. A tile goes to the class whose average it is closest to.

How to write a good table:

* **Several short descriptions per class rather than one long one.** CONCH reads at most 77
  tokens, and the CONCH paper reports that an ensemble of many prompts works better than a
  single prompt.
* **Mix the name, its synonyms, and one or two typical features**, as in our adenoma class:
  "pituitary adenoma", "pituitary neuroendocrine tumor", "densely packed monotonous tumor cells".
* **Give every kind of tissue on your slides a class of its own.** A tile is always assigned to
  the nearest class, so blood without a blood class lands wherever it fits least badly, possibly
  in tumor.
* **Mark the tumor class or classes with `tumor = yes`.** The vote counts a tile as tumor for a
  model when that model's most likely class is one of them.

Changing `prompts.csv` relabels every slide on the next run of step m3. A model remembers the
table it was trained with, and step m5 refuses slides labelled with a different one.

### Check the labels by eye

Nobody gets a ground truth from these models. After labelling, step m3 writes one page of 25
random example tiles per model and class to `results/<experiment>/label_check/`
(`conch_adenoma.jpg`, `musk_blood.jpg`, …), plus `vote_tumor.jpg` and `vote_not_tumor.jpg` for
the final decision. Look at them before training. A class whose examples do not show what its name
says needs better descriptions.

## II.3 The steps

| step | what it does | reads | writes |
|---|---|---|---|
| `step1_tile.py` | 256 px tiles at 0.25 µm/px, tissue only (as in part I) | `wsi/` | `tiles/<patient>/{x}_{y}.png` |
| `mean2_embed.py` | UNI2-h on a 448 px window around each tile, scaled to 224 px (0.50 µm/px) | `tiles/`, `wsi/` | `work/emb050/<patient>.npz` |
| `mean3_label.py` | the three zero-shot labels per tile, and the example pages | `tiles/`, `prompts.csv` | `work/zeroshot/<model>/<patient>.npz`, `results/label_check/` |
| `mean4_train.py` | 15 × five-fold held-out AUC, then the final model on all patients | `work/`, `labels/` | `work/mean_model/model.pkl`, `results/mean_training_report.txt`, `results/mean_cohort.csv` |
| `mean5_predict.py` | scores the slides of another experiment with that model | `work/`, `model.pkl` | `results/<slide>.txt`, `results/mean_predictions.csv` |
| `mean6_gradcam.py` | per-tile shares of the decision, Grad-CAM for the strongest tiles, optional deletion test | `work/`, `wsi/`, `model.pkl` | `results/gradcam/<patient>.png`, `<patient>_shares.csv`, `gradcam_tiles.csv` |

Slides scanned at another resolution are cut into squares of the same physical size (64 µm) and
scaled, so every step sees the magnification the model was built at. A resolution within 5 % of
0.25 µm/px (scanners report 0.2506) counts as 0.25.

## II.4 A worked run

**Train on your labelled cohort:**

    export HF_TOKEN=hf_...
    ./run_mean.sh train myproject proliferation

which runs step 1, m2, m3 and m4 on `wsi/proliferation/` and ends with
`results/proliferation/mean_training_report.txt`. On our 174 patients it reads:

    patients                               174, of them positive 50 (29 %)
    tumor tiles per slide, median          477 (range 11-1614)
    slides averaged over all tiles         16 (fewer than 64 tumor tiles)
    AUC, mean over 15 repetitions of the five-fold split   0.798 (sd 0.021, range 0.766-0.825)
    AUC, first repetition with 95 % bootstrap interval     0.779 [0.70, 0.85]
    at a threshold of 0.5 (0.50): sensitivity 0.24, specificity 0.94, accuracy 0.74
    at a threshold of the base rate (0.29): sensitivity 0.77, specificity 0.72, accuracy 0.74

Read the AUC before anything else. It is measured on patients each model did not see, and it is
the only statement about how well the model separates your classes.

**Score new slides.** Put them in an experiment of their own; they need no label sheet:

    mkdir -p myproject/wsi/new_cases && cp /somewhere/*.svs myproject/wsi/new_cases/
    ./run_mean.sh predict myproject new_cases proliferation

Every slide gets `results/new_cases/<slide>.txt` with: the slide's size and resolution, the
tiles examined and kept, each model's tile counts per class, the tumor tiles by the vote and
whether the slide fell back to all tiles, the score (log-odds) and the probability, the call at
0.5 and at the cohort's base rate with the held-out sensitivity and specificity of each threshold,
where the probability falls among the training patients, the model it came from, warnings, and
the prompts that made the labels. If `labels/new_cases.csv` exists, the AUC on the new slides is
written to `mean_external_auc.txt`. That number tells whether the model carries over to slides
from elsewhere.

**Explain the decision.** Because the model is linear on the mean embedding, a slide's score
splits exactly into one share per averaged tile,

    score = b + mean over the averaged tiles of t_i,    t_i = v . (x_i - mu),    v = coef / scale

with `x_i` the tile's UNI2 embedding and `mu`, `scale`, `coef`, `b` taken from the saved model.
A positive share pushes toward the positive class. Step m6 writes every share to
`<patient>_shares.csv`, so where on a slide the decision comes from needs no gradient method.

For the tiles with the largest shares in each direction it goes one level deeper. UNI2 and the
logistic regression form one chain from the pixels to `t_i`, so Grad-CAM follows the gradient of
the share back to UNI2's last block, whose 16 x 16 patch tokens cover the 224 px window. The window
is re-cut from the slide as in step m2, and the dashed square in the figure marks the tile itself.

    ./run_mean.sh explain myproject new_cases proliferation
    python pipeline/mean6_gradcam.py --root myproject -e new_cases --trained-on proliferation \
           --patients n71722,n384019 --top 3 --check

`--check` covers the top tenth of the patches by the map, and a random tenth, with the window's
mean colour and recomputes the share. On our cohort covering the top tenth lowered a tile's share
about twice as much as a random tenth (median 0.71 against 0.43, larger in 47 of 56 tiles), so the
maps carry information. They should still be read with care. The top tenth carried only about a
sixth of a tile's share, the maps rest as much on the surroundings as on the tile, and one tile is
a small part of a decision that averages a median of 477 tiles. Covering the top quarter of the
patches in every averaged tile of every patient (109703 tiles) lowered the cohort AUC from 0.78 to
0.71, against 0.76 for a random quarter, a difference of 0.046 [0.013, 0.079]. With a tenth of the
patches the drop was 0.75 against 0.77, a difference of 0.014 [-0.001, 0.030]. So the maps also
matter for the patient's decision, while no small region decides it. The maps show what the model responds to, and what the highlighted tissue is
remains for a pathologist to say. Patients of the training experiment were seen by the final model,
so their maps explain that model and are not held-out results.

## II.5 Checked against our own results

* **Training** (step m4) on our stored per-tile data reproduces the published numbers exactly:
  0.798 over the 15 repetitions, every held-out prediction of the first repetition identical.
* **One slide from the raw .svs** (n71722): step 1 kept 2302 tissue tiles against 2255 of the CLAM
  tiling behind our results, about 80 % of the tile centres coincide (the grids are offset by a
  fraction of a tile). Steps m2 and m3 then gave the same 82 % tumor share. Scored by a model that
  had not seen this patient: p = 0.728 from the new pipeline, 0.723 from our stored tiles; the two
  slide vectors have a cosine of 0.9998.
* **Embeddings** at 0.50 µm/px: cosine 1.0000 with the stored ones, tile by tile.
* **Labels**: CONCH 99.6–99.9 %, KEEP and MUSK 100 % the same class as the stored labels.
* **The whole pipeline from the raw slides**, all 174 patients (step 1, m2, m3, m4 with this code,
  about 20 h on one RTX 4090 node): AUC 0.776 (sd 0.021, range 0.727-0.804) over the 15
  repetitions, against 0.798 for our published pipeline. The difference is within one standard
  deviation of the spread over repetitions. Step 1 keeps every tissue tile (median 7139 per slide),
  where our published features used at most 2000 per slide, so the two runs average different tiles.
* **Grad-CAM** (step m6) on the model and files of that full run: the score rebuilt from the
  per-tile shares equals the score of step m5 to four decimals (n71722, +1.9552), the shares of the
  re-cut windows match the stored embeddings to about 0.005, and covering the top tenth of the
  patches lowered the share more than a random tenth in 6 of 6 tiles (median 0.94 against 0.30).

### A trap in CONCH with current transformers

CONCH's tokenizer marks a word that follows a space, and the model was trained with the first word
of every caption marked as well. transformers 4.36 tokenizes that way, 4.57 does not: the first
word of every prompt becomes a different token, every class vector moves, and 10–18 % of the tiles
change their label with no error or warning. `mean_common.conch_texts` checks what the installed
version does and restores the trained tokens, so the labels are the same under both (checked:
110 of 110 prompts give identical token ids). Steps 3 and m3 both use it. If you call CONCH from
your own code, do the same.

### Why every version is pinned

That trap is the reason `requirements.txt` fixes every version. The pinned set was installed from
scratch into an empty environment and compared with the versions our labels were made with
(transformers 4.36 for CONCH, 4.49 for KEEP and MUSK): all three tokenizers give identical token
ids for all 110 prompts, and the labels of two test slides (2036 tiles) are identical for every
tile and every model, probabilities included. If you change a version, rerun step m3 on a few
slides of a finished project into a new experiment and compare the labels before trusting it.

A pip install of MUSK from its repository leaves out MUSK's tokenizer file (only an editable
install has it). Step m3 then fetches that file once from the pinned MUSK commit and checks its
hash, so this needs no action from you.

Measured costs, one 40x slide of 2302 tissue tiles: step 1 4.5 min on one core, step m2 about
2 min on an RTX 2060 SUPER, step m3 under 2 min for all three models on an RTX 4090. Step m4 over
174 patients takes about a minute on the CPU.

## II.6 Settings

| flag | step | default | |
|---|---|---|---|
| `--labellers` | m3, m4 | `conch,keep,musk` | a subset, if a model is out of reach; not the published rule |
| `--min-votes` | m4 | 2 | how many labellers must call a tile tumor |
| `--min-tumor-tiles` | m4 | 64 | below this, the slide is averaged over all tiles |
| `--repeats` | m4 | 15 | repetitions of the five-fold split |
| `--mpp` | 1, m2 | from the slide | resolution, when the metadata lacks or misstates it |
| `--all-slides` | 1 | off | tile slides that have no row in the label sheet |
| `--patients` | m6 | all | comma-separated patient keys to explain |
| `--top` | m6 | 3 | tiles explained per direction and patient |
| `--check` | m6 | off | deletion test, top tenth against a random tenth of the patches |

The tumor rule, the labellers and the prompts are stored in the model, and step m5 uses those, so a
new slide is always summarised the way the training slides were.

## II.7 Citing

* Chen et al. (2024), UNI · Lu et al. (2024), CONCH · Zhou et al. (2024), KEEP · Xiang et al.
  (2025), MUSK
* Selvaraju et al. (2017), Grad-CAM

## License

The code is released under the MIT License, see `LICENSE`. The foundation models it downloads
(UNI2-h, CONCH, KEEP, MUSK) come with their own terms, which you accept on their Hugging Face pages.
