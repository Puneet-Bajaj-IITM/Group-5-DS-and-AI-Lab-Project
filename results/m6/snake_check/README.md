# M6: retraining the snake check with new kinds of non-snake (`distil_oi_v3`)

**Status: run on Kaggle; not kept, so `distil_oi` stays.** We asked whether adding new kinds of non-snake photo would cut the false snakes of the M5 snake check. It did not. The shuffled-label control called 98.7% of validation non-snakes a snake, as it should. `distil_oi_v3` kept 99.27% of validation snakes with 31 of 600 non-snakes passed (cut 0.160), the same count as `distil_oi` (31). But more dev no-snake clips started a sighting at every latency (0.1, 0.25, 0.4 and 0.8 s): 147 / 125 / 121 / 101 against 134 / 118 / 110 / 91. Rules 1 to 3 pass and rule 4 fails (`results/decision.json`). We fixed the recipe and the decision rule below before any run, so the result could not move them.

## Why

The M5 snake check `distil_oi` calls 5.17% of validation non-snakes a snake (31 of 600). As the app runs it (snake check, then 3 snake frames in a row), 6 of the 8 no-snake test clips still reach "Dangerous". These are a chameleon, a river scene, eels, a slug, a glass lizard and a slow-worm. The check passes 40 to 90% of their frames (`results/m6/video_gate/results/frames.csv`). The live camera also passed the check on a striped screen.

Two earlier fixes did not help. More of the kinds the model already knows did not work: M5's retry `distil_oi_v2` added more eels and legless lizards and got 5.67%. A window-mean rule over P(snake) also failed on dev clips (`results/m6/video_rule/`). So this variant adds kinds of photo the model has never seen.

**What shaped these kinds.** We chose them from the video failures on the **test** clips, not from validation. We used only the test clips' names and categories, and no test clip was read again for this work. As a result, the 8 no-snake test clips are no longer a clean test for this model. A test-clip result for `distil_oi_v3` must not be reported as a test result. Validation was not fresh before this either, because M5 shaped its training data twice from validation errors.

## The recipe (fixed before the run)

`distil_oi_v3` is `distil_oi` exactly, with the new kinds added: EfficientNet-B0 (`efficientnet_b0.ra_in1k`), three-way head, BioCLIP feature distillation (weight 1.0), 12 epochs of 48,000 draws, class shares snake 0.45 / lookalike 0.3 / other 0.25, batch 96, AdamW at lr 6e-4, seed 42, the same augmentation and the same cut rule (the highest P(snake) at which 99% of the 7,999 calibration snakes pass).

The training data is distil_oi's data (notebook 19's training split, the 1,317 hard negatives, `negatives_v1`, `openimages_v1`) plus `negatives_v3` and `openimages_v3`. M5's round-two lookalikes (`negatives_v2`) are left out, as they were for distil_oi, and `stage.py` refuses them. We checked that the staged set minus the two new sets equals distil_oi's 13,978 non-snake rows, path for path. We also checked that the snake lists and the 600 validation non-snakes are identical to M5's.

We make one run and no further iterations. `distil_oi` stays as the fallback.

**The control.** `distil_oi_v3_shuffled` uses the same data with the training labels shuffled. Like M5's shuffled control, it runs 3 epochs without the teacher. It must fail (M5: 98.5% false snakes). If it passes, the evaluation is broken and the run tells us nothing.

### The new kinds

Every new kind goes in the **other** class. M5's lookalike class holds only the long, thin, snake-shaped animals (caecilian, earthworm, eel, legless lizard, worm lizard), and lizards with legs were already "other" (`other_reptile_india`).

The cap is about **500 photos a kind**, so the 3,186 new photos are 28% of the other class (11,405). That makes them about 7% of all training draws. This is enough for the model to see every kind many times. The people, hands and ropes that brought M5's Open Images false snakes down from 7.0% to 3.2% still make up most of the other class. Each kind is also about half the size of each of M5's 900-photo iNaturalist sets.

| Kind | Source (ids checked against names by the collector) | Wanted | Kept |
|---|---|---:|---:|
| gastropod (snails and slugs) | iNaturalist Gastropoda 47114 (300), Limacidae 62471 (100), Arionidae 47778 (100) | 500 | 498 |
| chameleon | iNaturalist Chamaeleonidae 32805, worldwide | 500 | 496 |
| lizard | iNaturalist Agamidae 31096 (150), Gekkonidae 33177 (120), Scincidae 36982 (120), Varanidae 39392 (110), worldwide | 500 | 498 |
| screen | Open Images Television, Computer monitor, Mobile phone, Tablet computer, Laptop | 500 | 449 |
| stripe_pattern | Open Images Pattern, Plaid, Tartan, Zebra crossing, Textile, Curtain, Rug | 500 | 343 |
| water_scene | Open Images River, Stream, Creek, Pond, Lake, Sea, Ocean, Waterfall, Watercourse | 500 | 463 |
| ground_scene | Open Images Leaf, Branch, Twig, Grass, Rock, Soil, Moss, Bark, Pebble | 500 | 439 |

**Overlap with M5.** M5's `other_reptile_india` set (Squamata in India, not snakes) already covers some Indian lizards. The new lizard and chameleon sets are worldwide, and a photo already in any M5 set is skipped by source id. Five iNaturalist photos were dropped as within 8 pHash bits of an earlier photo, and three as repeats within the new set.

**Same rules as M5, using M5's code.** `collect.py` runs `collect_negatives_v2.py` (iNaturalist) and `collect_openimages.py` (Open Images) unchanged, with only the lists and paths set. The rules are:

- research grade, one photo per observation, CC0 / BY / BY-SA / BY-NC / BY-NC-SA (open licences first);
- Open Images V7 validation and test with human-checked labels and CC BY 2.0 only;
- no owner with a photo in notebook 19's validation or test split;
- more than 8 pHash bits from every notebook 19 photo, every M5 negative set and each other.

There is one addition for Open Images. A photo with any animal label (the Animal subtree or an animal word; checked, machine-made or boxed) is dropped, just as a snake-labelled photo is. This keeps the screens, patterns and scenes free of animals. 49,319 Open Images photos carry a snake or animal label. `stage.py` runs M5's `stage_dataset.py`, and both of its refusal checks passed: 0 training owners in notebook 19's validation or test split, and 0 training photos within 8 bits of one.

**Licences.** iNaturalist (1,492): CC BY 580, BY-NC 490, BY-SA 253, CC0 158, BY-NC-SA 11, so 34% are
non-commercial. Open Images (1,694): all CC BY 2.0. The counts are in `data/<set>/report.json`.

### What the contact sheets showed

Before the full collection we looked at a sample of 20 photos a kind (`data/*_sample/report.json`). None of the 142 sample photos showed a snake, and no kind was dropped. What we saw:

- **Gastropods**: snails and slugs, including leopard slugs (*Limax*) that are long and spotted, which is the case
  the slug clip needs.
- **Chameleons**: some are night shots in which the chameleon is a small part of the leaves.
- **Lizards**: agamids, geckos, skinks and monitors. One monitor is mostly hidden in brush.
- **Screens**: mostly TVs, monitors, phones and laptops. A few are off-target (a plate of food, headphones) because
  the label applies to something in the background.
- **Patterns**: the broadest kind. It has mandalas, plaid shirts on people, rugs, curtains and zebra crossings. Few photos show plain stripes.
- **Water**: rivers, streams, waterfalls, lakes and coasts, some with boats.
- **Ground**: leaves, branches, grass, rocks, moss and pebbles. There is little true leaf litter.

A random 35 from the full sets (5 a kind) showed no snake either. One small skink on a rock looks long, but it has legs. We also checked the full sets and found no empty cells, no licence outside the list, no held-out owner and no repeated photo. Re-hashing 20 random files per set matched the stored pHash in 20 of 20 cases. The nearest new photo to a validation or test photo is 10 bits away. As a control, a validation photo's own hash is 0 bits from the bank.

## Decision rule (fixed before any score)

`distil_oi_v3` replaces `distil_oi` only if all four of these hold, read from `after_run.sh`'s output:

1. **The control fails.** `distil_oi_v3_shuffled` calls at least 90% of validation non-snakes a snake.
2. **Snakes kept.** At least 99.0% of the 17,151 validation snakes are kept, with the cut fitted on calibration.
3. **False snakes.** At most 31 of the 600 validation non-snakes are called a snake, which is no worse than distil_oi. Two seeds of distil_oi gave 31 and 32, so a gap of 3 photos or fewer either way is noise.
4. **Dev video.** At every latency (0.1 / 0.25 / 0.4 / 0.8 s), fewer dev no-snake clips start a sighting than
   distil_oi's 134 / 118 / 110 / 91 of 603, and the number of dev snake clips that start one is at most 4 (1% of
   404) below distil_oi's 375 / 367 / 358 / 343.

If any one fails, `distil_oi` stays. We will not retune the cut, the shares or the kinds after seeing a score.

**What these checks can see.** Validation holds none of the new kinds. Its 600 non-snakes are caecilians, eels, legless lizards, earthworms, other animals, people, hands, ropes, cats, dogs and T-shirts. The dev video clips are those 600 photos as synthetic clips, plus M5's three tuning clips (chameleon, eagle, river). So only the chameleon and river clips test a new kind directly. Rules 3 and 4 mostly check that nothing got worse. They cannot show the gain on slugs, screens or water, and that needs fresh clips that are not test clips.

## Dev-video check, ready for the new model

`video_dev.py` scores `tune_video_rule.py`'s dev clips (400 synthetic snake clips and the 4 real dev snake clips; 600 synthetic non-snake clips and the 3 tuning negatives) with any snake-check ONNX and cut. It uses the app's rule: P(snake) >= cut, then 3 snake frames in a row. The p_snake cache is keyed on the ONNX file, so a new model is scored afresh. On `distil_oi` it reproduces `results/m6/video_rule/results/chosen.json` exactly (`results/video_dev_distil_oi.json`):

| Latency | Dev no-snake clips that start a sighting (of 603) | Dev snake clips that start one (of 404) |
|---|---:|---:|
| 0.1 s | 134 | 375 |
| 0.25 s | 118 | 367 |
| 0.4 s | 110 | 358 |
| 0.8 s | 91 | 343 |

As a control, the same run with a cut above 1 starts 0 clips of either kind.

We tested `after_run.sh` end to end on a copy of distil_oi's kernel output. It reproduced M5's validation result (31 of 600, 99.20% kept, cut 0.20484977503483762), M5's parity (1,000 snakes, at most 0.007, 0 flips) and the four video numbers above. The re-exported ONNX was byte-identical to M5's.

## CPU smoke test

`smoke.py` runs a filled-in kernel on a tiny copy of the staged set: 4 non-snakes per origin with the new sets first, and 16 calibration snakes standing in for the training snakes, which are only on Kaggle. It uses the `m3-final` venv (torch 2.15, timm 1.0.31, open_clip 4.2.2) and BioCLIP from its local weights (`m5-g4-probe/bioclip_weights`), so nothing is downloaded. Both kernels ran: one epoch, 24 training photos, the teacher on the 24 (512-d) for `distil_oi_v3`, 10 photos scored, all logits finite. As a control, the v3 kernel run on M5's staged set stops with "no negatives_v3 photos".

## GPU time

The `distil_oi` kernel log shows 84 min on a T4: about 2 min of setup, 24 min of BioCLIP embeddings for 91,046 photos, 12 epochs of about 268 s each (54 min; fixed by the 48,000 draws, whatever the data size) and 4 min of scoring. With 94,232 training photos, the teacher takes about 25 min, so **`distil_oi_v3` is about 85 min**. The shuffled control matches M5's shuffled run (3 epochs, no teacher), which took **41 min**. That is about 2.1 T4 hours in all.

## Running it (from `work-dirs/ds-lab-feasibility`, as Vikas)

```zsh
# 1. the private dataset (staged here; this creates it on Kaggle)
m6-results/kg_vikas.sh datasets create -p m6-results/snake_check/data/kaggle_dataset --dir-mode zip
m6-results/kg_vikas.sh datasets status vikas25s/sg-m6-g4-train          # wait for "ready"
# 2. the two kernels (private, T4)
m6-results/kg_vikas.sh kernels push -p m6-results/snake_check/kernels/distil_oi_v3
m6-results/kg_vikas.sh kernels push -p m6-results/snake_check/kernels/distil_oi_v3_shuffled
m6-results/kg_vikas.sh kernels status vikas25s/sg-m6-g4-distil-oi-v3     # Kaggle turns "_" into "-" in the slug
# 3. after each finishes: fetch, export, evaluate, parity, dev video
m6-snakecheck/results/m6/snake_check/after_run.sh distil_oi_v3 .
m6-snakecheck/results/m6/snake_check/after_run.sh distil_oi_v3_shuffled .
```

To rebuild the kernel folders, run `python m6-snakecheck/results/m6/snake_check/make_kernels.py --out m6-results/snake_check/kernels`. The dataset folder is rebuilt with `stage.py` (see its docstring; the inputs are `m5-results/g4/data/{negatives_v1,openimages_v1}` and `m6-results/snake_check/data/{negatives_v3,openimages_v3}`).

## Files

| Path | What it is |
|---|---|
| `collect.py` | The new kinds, through M5's two collectors; `--sample` writes a 20-a-kind sample and contact sheets |
| `stage.py` | The Kaggle dataset folder through M5's `stage_dataset.py`, plus `dataset-metadata.json` |
| `make_kernels.py` | The two kernel folders through M5's `make_kernels.write_kernel`; the variants live in M5's `kernel/train_g4.py` |
| `smoke.py` | CPU smoke test of a kernel on a tiny copy of the staged set |
| `after_run.sh` | After a run: fetch, export, M5's evaluation and parity, then `video_dev.py` |
| `video_dev.py` | Dev-clip video check of any snake-check model |
| `data/<set>/report.json` | Counts, owners and licences of each new set and of its 20-a-kind sample |
| `logs/g4_data_manifest.json`, `logs/dataset-metadata.json` | What the staged dataset holds, with the separation checks |
| `results/video_dev_distil_oi.json` | The dev-video baseline |

Photos, manifests, contact sheets, the staged dataset and the kernel folders are in
`work-dirs/ds-lab-feasibility/m6-results/snake_check/`, outside git.

## Not checked

- **The gain itself.** No measure available to us before test contains slugs, screens, patterns or water scenes, except the chameleon and river dev clips. This held before the run; the run then found no gain on the dev clips (Status, above).
- **Snakes on branches and in water.** Chameleons, lizards and water scenes look like the settings of vine snakes, bronzebacks and water snakes. If the model grows less sure about those snakes, the cut falls, as it did for distil_oi_v2. Watch the "vine snakes and bronzebacks" and "other water snakes" groups in `g4_eval.json`.
- **Patterns are not stripes.** Only 22 zebra crossings, 9 tartans and 5 rugs survived the filters. Most of the kind is generic "Pattern" and textiles, so a striped screen is not directly represented.
- **Owner separation beyond notebook 19** is checked as in M5 (iNaturalist logins and Flickr authors only).

**Next move.** Keep `distil_oi`. No-snake video needs real no-snake video for training and tuning. The steps under "Running it" are the ones that produced the result above, kept for a rerun.
