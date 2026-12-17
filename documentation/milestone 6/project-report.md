# Milestone 6: Final technical report, Milestones 1 to 6

SerpentGuard AI · Group 5 · IIT Madras DS and AI Lab<br>
Team lead: Jayesh Bansal. Milestone lead for M2 to M5: Puneet Bajaj. Members: Vikas, Puneet Bajaj and Manas Rastogi.<br>
Submitted 10 December 2026 and updated on 13 December 2026. The team's signatures are at the end.

## Summary

**The argument in three lines.**

1. **What is broken.** On the locked test in M5, the app missed its safety mark: the lower bound on WHO-listed snakes
   called dangerous was 0.946 as the app runs it, against a mark of 0.95. On 24 of 32 no-snake video runs the
   app still shows "Dangerous".
2. **What it costs.** A venomous snake called "not on the WHO list" can make someone relax or skip hospital. A
   false "Dangerous" costs a wasted trip and sometimes a killed snake.
3. **What closes it, and what does not.** Refitting the thresholds behind the snake check lifts validation WHO recall
   to 0.988, but one harmless snake in three is now called dangerous. The video problem is not solved: the app's path
   still shows "Dangerous" on 24 of 32 no-snake clip runs.

SerpentGuard is an Android app that tells a person in India whether a snake in a photo or video may be dangerous, and
it works without an internet connection. It names the likeliest of 184 Indian snake species and gives one of three
verdicts: "Dangerous", "Not on the WHO list, still keep away", or "Unknown, treat it as venomous". The same screen
offers SOS, first-aid and rescuer contacts. It is decision support, not medical advice.

We built it over six milestones. In M2 we built a dataset of 121,566 licensed iNaturalist photos. In M3 we chose and
tuned the models on a 16% subset. In M4 we trained them on the full data and moved them into a Flutter app. In M5 we
froze the whole pipeline and scored it once on a locked test split of 18,533 held-out photos. In M6 we worked on what
that test and the review showed was still wrong.

The pipeline on the phone has five learned parts. A snake check (EfficientNet-B0, 8.1 MB) decides if there is a snake
at all. A detector (YOLO26n) and a U-Net find the crop. A species classifier (MobileViT-S with an ArcFace head, 20.8 MB)
names the snake. Decision rules, fitted on a separate calibration set, turn its outputs into a verdict. In video, a
lock pools frames and holds the answer.

**Codes used in this report.** G1 to G5 are the five goals fixed in M4 (section 1.3): G1 scenery, G2 species reached,
G3 the comparison against B1, G4 non-snakes, G5 video. B1 is the closest published model, Bolon et al. (2022). The
other names (`distil_oi`, M5_KD, DR0, theta_d and the rest) are defined where they first appear and in Appendix B.

**Headline results, good and bad.**

| Question | Result | Source |
|---|---|---|
| Locked test, M5 (scored once): goals met | 5 of 6. Scenery gap 0.057; 89 species at F1 0.5; tie with the published model B1; 5.00% non-snakes called a snake with 99.31% of snakes kept; at most 1 change per video clip | M5 report, Table 1 |
| Locked test, M5: safety (WHO-listed snakes called dangerous, lower bound) | **Failed**: 0.926 behind the M4 gate (the declared goal), 0.946 behind the snake check as the app runs it, against a mark of 0.95 | M5 report, section 4.1 |
| M6: safety thresholds refitted behind the snake check (calibration fit, validation report) | Calibration bound 0.974; validation WHO recall 0.988 (95% interval 0.982 to 0.994). The cost: 33.6% of harmless snakes called dangerous, up from 22.6% | `results/m6/thresholds/m6_thresholds.json` |
| M6: an "Unknown" answer for unseen species | Photos of 49 species the model never trained on that get a harmless species name: 37 of 451, down from 118 with the frozen M5 thresholds behind the snake check. About 17% of known validation photos now get "Unknown" | same file |
| M6: no-snake videos | The app's video path (snake check plus 3 snake frames in a row) still shows "Dangerous" on 24 of 32 no-snake clip runs (32 of 32 in M5). **Not solved** | `results/m6/video_gate/results/summary.json` |
| M6: several snakes in one photo | Each boxed snake gets its own name, and in video its own lock; every result warns that a touching snake can be missed. Both snakes found in 90 of 300 joined validation pairs; on real photos of touching snakes, every snake boxed in 1 of 55. Three detector retrains did not meet their marks; the best, on 79 team-boxed photos, boxed 61 of 140 real snakes against 46 | section 6.7 |
| M6: two tries not kept | A video rule on the mean P(snake) did not meet its own bar; a snake check retrained with seven new kinds of non-snake started more dev no-snake sightings, so `distil_oi` (the M5 snake check) stays | sections 6.6, 6.8 |
| M6: fresh photos from indiansnakes.org (never in our data) | Top-1 species 57.5%; 54 of 55 WHO-listed photos called dangerous | section 6.9 |
| Indian photos | Score 18 points lower in top-1 than photos from outside India (0.604 against 0.782 on test) | M5 report, section 4.5 |

One rule runs through every number below. The locked test was scored once, in M5, and nothing in this report re-scores
it to claim a pass. The M6 thresholds were fitted on calibration photos and are reported on validation. The only fresh
photos in M6 are the indiansnakes.org set.

**Where the numbers come from.** Every number names its file or report section. Paths are relative to the repository
root. M1 to M5 results are in `results/m3`, `results/m4` and `results/m5`, and each milestone report is in
`documentation/milestone N/project-report.md` (called "the M*N* report" below). M6 results are in `results/m6/`, the
web demo in `deploy/space/` and the app's thresholds in `app/assets/model/pipeline.json`.

## 1. Problem, users and goals

### 1.1 The problem

The Million Death Study estimated 46,000 snakebite deaths in India in 2005, more than 20 times the official figure
(M1 report, section 1). A person who meets a snake may panic, kill a harmless one, or walk up to a venomous one they
take for harmless. So the question the app answers is a practical one: may this snake be dangerous?

Answering it from a photo is a fine-grained problem. Close relatives differ in scale counts and head detail, markings
change with age, and the data are heavily imbalanced: the largest class has 547 times the photos of the smallest (M2
report, section 5).

The published model closest to our task, Bolon et al. (2022) [1], is a 1.13 GB ViT-L trained on 772 species
worldwide. It knows 62 of our 184 classes and needs a server (M3 report, section 3.4). We call it **B1**.

### 1.2 Users and scope

| In scope | Out of scope |
|---|---|
| A still photo, a recorded video and the live camera, through the same models | Bite diagnosis, treatment or any claim that an area is safe |
| 184 snake species recorded in India, of India's 300 or more (M4 report, section 2) | Naming species outside the 184; these should get "Unknown" |
| Fully offline on an Android phone | Generated text: all safety text is fixed and quoted |
| SOS, hospitals, rescuer and vet contacts, offline Bluetooth alerts | Medical advice of any kind |

Our main users are people in homes, farms and campuses who meet a snake they do not know. Snake rescuers and forest
staff can use the photo mode to triage calls. Doctors are not users, because species ID never replaces clinical
assessment (M1 report, section 1.2).

### 1.3 Goals and how they changed

M1 proposed eight targets (O1 to O8), including macro-F1 0.80 on 27 species and an ECE target (M1 report, section
1.3). Once we had the dataset (M2) and the first models (M3), we replaced most of them
with five goals and a safety rule, fixed in the M4 design on 16 November 2026, before any M4 run (M4 report,
section 1):

| Goal | What it asks | Mark |
|---|---|---|
| G1, scenery | Top-1 as is minus top-1 with the snake pasted onto another species' scenery | at most 0.084 (half of M3's gap) |
| G2, species reached | Measurable species (at least 5 photos) with F1 at least 0.5 | at least 80 |
| G3, against B1 | Our top-1 and macro-F1 minus B1's, on B1's 62 species, photos uploaded from 2022 | higher, or tied within the 95% photographer interval |
| G4, non-snakes | Non-snake photos called a snake; real snakes kept | at most 5%; at least 99% |
| G5, video | Changes of the shown species after the first answer, per real clip | at most 1 |
| Safety | Lower bound (5th percentile over photographer resamples) of the share of WHO Category 1 and 2 snakes called "dangerous" | at least 0.95 |

Safety matters most, and the reason is the two errors do not cost the same. A venomous snake called "not on the WHO
list" can lead someone to relax or skip hospital. A harmless snake called "dangerous" costs a wasted trip and
sometimes a killed snake. So every threshold is fitted to meet the recall bound first, and false alarms are whatever
that leaves (M5 report, section 3).

We dropped two M1 promises and recorded the reasons in the M4 report ("Promises made and dropped"): location
re-ranking (the model takes no location) and object tracking (the lock pools frames instead).

### 1.4 The TA's KPIs for the final review

The TA listed these KPIs on 30 November 2026. This is where each one stands at the end of M6 (details in section 6):

| KPI | Where it stands | Section |
|---|---|---|
| WHO Category 1 and 2 recall | Validation 0.988 (0.982 to 0.994) behind the snake check with the M6 thresholds; the M5 test bound was 0.946 with the frozen thresholds | 6.3 |
| False snakes at most 5% with at least 99% of snakes kept | M5 test: 5.00% and 99.31% (`distil_oi`). The M6 retrain did not beat it (6.8) | 6.1, 6.8 |
| "Unknown" for unseen species and unrelated inputs | Unseen species named harmless: 37 of 451. A non-snake photo, such as a person, gets "No snake found" | 6.4 |
| Scenery swap | M5 test gap 0.057 (mark 0.084); models unchanged in M6 | 6.1 |
| Multi-snake lock; no-snake feeds never "Dangerous" | Each boxed snake has its own lock (unit-tested, unmeasured on real clips); both snakes found in 90 of 300 joined validation pairs, every snake in 1 of 55 real photos of touching snakes. No-snake video still shows "Dangerous" on 24 of 32 runs | 6.5, 6.7 |
| Latency | Photo 2.5 s, live verdict 655 ms on a Galaxy S23 FE (M5). The native photo path is built; its time on the phone is not measured yet | 6.10 |
| Offline rescuer lookup, addresses, two-phone Bluetooth SOS | Offline directory with 12 sourced contacts, including Farrukhabad Forest Department and UP Forest Department referrals; Vikas reports a two-phone nearby alert arrived within 10 s. Local responder coordinates and third-phone relay are not established | 3.8, 6.10 |

## 2. Data

### 2.1 Snake photos

We collected the snake species recorded in India on iNaturalist by taxon id, because a name search for *Naja naja*
returned a damselfly. We then downloaded their research-grade photos from anywhere in the world, so that rare Indian
species have enough examples. Test photos stay Indian (M2 report, section 2).

| Item | Value |
|---|---|
| Raw download | 182,497 photos, no failed downloads |
| Final dataset | 121,566 photos, 62,772 observations, 15,842 photographers |
| Classes | 184 species with at least 20 usable photos (56 tier 1 with 400 or more, 128 tier 2), 69 genera, 13 families |
| WHO-listed classes | 16 (6 Category 1, 10 Category 2), 15,719 photos |
| Taken in India | 37.8% overall; `test` is 100% Indian |
| Size | 16.4 GB; 99.6% of photos have a 500 px long side |

Source: M2 report, sections 1 and 2.

**Cleaning** (M2 report, section 4). We removed 928 exact duplicates (SHA-1), 30 photos filed under two species, 36
tiny files, 59,752 photos under restricted licences (all rights reserved and no-derivatives) and 185 near copies
across splits (within 4 bits of perceptual hash). The 4-bit rule came from the data: within 2 bits, 89.5% of matches
were the same species, while at 5 to 8 bits only 8.5% were. We kept dark photos and fix their exposure instead,
because dropping them would remove night species unevenly.

### 2.2 Splits

| Split | Photos | Photographers | Classes | Taken in India | Role |
|---|---:|---:|---:|---:|---|
| train | 85,067 | 11,272 | 184 | 37.4% | training (49,782 after caps, section 2.3) |
| calibration (inside train) | 7,999 | | 111 | | fitting every threshold, tau and cut |
| val | 17,151 | 2,249 | 176 | 37.1% | choosing models; reporting M6 |
| test | 5,144 | 460 | 148 | 100% | locked; scored once in M5 |
| test_extra | 13,389 | 1,894 | 162 | 14.7% | locked; scored once in M5 |
| unknown_pool | 815 | 255 | 97 species | 82.2% | the "Unknown" answer only, never trained |

Source: M2 report, section 11; M4 report, Table 5.

We split by photographer, not by photo. One photographer often posts the same snake, camera and place many times, so a
photo split would put near copies on both sides and inflate scores. We used `StratifiedGroupKFold` with 7 folds and
seed 42, grouped by photographer and stratified by species. The held-out fold (18,533 photos) is split in two:
`test`, Indian photos uploaded from 1 January 2022, which B1 cannot have trained on, and `test_extra`, the rest. M5
checked the held-out set against every other split and found 0 shared observations, files, exact perceptual hashes or
photographers with train or validation (M5 report, section 2.2).

### 2.3 Calibration photos, caps and imbalance

**Calibration photos.** These are 7,999 training-split photos in 111 classes, from photographers who are outside the
M3 subset and the full training list (M3 report, section 3.1; M4 report, Appendix A). They hold 566 WHO-listed photos
(M3 report, section 2.3). We fit thresholds here and never on validation, so validation stays an honest check of each
fit.

**Imbalance.** Training keeps up to 50 photos per photographer per species and 1,000 per species. A sampler draws each
photo with weight 1/sqrt(class size), times 1.6 for Category 1 and 1.35 for Category 2. On the training split the caps
cut the largest-to-smallest ratio from 876 to 100, and a sampled epoch to 15.6; the effective number of classes rose
from 31.9 to 118.6 (M2 report, section 9). Full training used 49,782 photos after the caps and after removing every
calibration photographer (M4 report, Table 5).

### 2.4 The unknown pool

The unknown pool is 97 species with too few usable photos to be classes: 815 photos, never trained on. Since M3 we
score the 451 photos of 49 of these species (M3 report, section 5.3; M4 report, Table 5). In M6 we split those 49
species in two by species (seed 42). The cut for "Unknown" is read on one half and only scored on the other
(`results/m6/unknown/unknown_sweep.py`). Two WHO-listed species, *Bungarus sindanus* and *Naja sagittifera*, are in
the pool (M2 report, section 5).

### 2.5 Non-snake photos

| Set | Size | Used for | Source |
|---|---|---|---|
| Notebook 19 non-snake set: Open Images V7 (CC BY 2.0) and iNaturalist lookalikes (caecilians, earthworms, eels, legless lizards) | 2,999 photos (2,500 and 499), 11 categories, split 60/20/20 by owner | training the gates; 600 validation and 600 test photos | M4 report, Table 3 and section 7.7 |
| `distil_oi` negatives (iNaturalist hard negatives and Open Images people, hands, ropes, everyday things) | 13,978 non-snake rows in all | training the M5 snake check | `results/m6/snake_check/README.md`; `results/m5/g4/README.md` |
| M6 new kinds (`distil_oi_v3`) | 3,186: slugs and snails 498, chameleons 496, lizards 498, screens 449, patterns 343, water scenes 463, ground scenes 439 | the M6 snake-check retrain (not kept, 6.8) | `results/m6/snake_check/README.md` |

No non-snake owner in training has a photo in the validation or test split of notebook 19, and no training photo is
within 8 pHash bits of one (same README).

### 2.6 Masks

Grounding DINO found each snake with the prompt "a snake.", a second pass found hands and gloves, and SAM 2.1 turned
the boxes into masks with the hands cut out. Of 85,067 training photos, 82,354 got a mask and 63,438 pass the quality
rules. An early by-eye pass on 491 masks found about 84% good, 10% partial and 6% wrong (M2 report, section 10). SAM
only makes training labels. It does not run on the phone, and validation and test photos have no SAM masks.

### 2.7 Video

There is no public species-labelled snake video set, so we use video for evaluation only (M2 report, section 12).

| Set | Clips | Used for | Source |
|---|---|---|---|
| Synthetic clips of validation photos (motion, blur, low light, leaves) | 200 in M3; 1,007 dev clips in M6 (404 snake, 603 no-snake) | tuning only | M3 report, section 5.3; `results/m6/video_rule/results/chosen.json` |
| Real dev clips (Wikimedia Commons) | 4 snake, 3 no-snake | tuning the lock | M4 report, Table 3; M5 `g5/README.md` |
| Real test clips | 22 new (M5) and 6 old (M4) snake clips, 8 no-snake clips | G5 on test | M5 report, section 2.1 |

### 2.8 Licences

The dataset holds only CC0, CC BY, CC BY-SA, CC BY-NC and CC BY-NC-SA photos, with each photographer's licence and
credit in `metadata.csv`. Most are CC BY-NC, which suits a course project but not a commercial release (M2 report,
section 12). The public repository holds only credited CC photos. Of the M5 test clips, 20 snake clips and 3 no-snake
clips are YouTube uploads marked "Creative Commons Attribution" with no version, and they need review before we show
them (M5 report, section 7.4). The indiansnakes.org photos carry their photographers' watermarks and stay out of the
public repository (`results/m6/indiansnakes/README.md`).

## 3. System design

### 3.1 The pipeline

One path runs in three places: on the phone, in the Python reference the app is tested against, and in the web demo.

```text
photo or video frame
  -> exposure fix: CLAHE on lightness when mean brightness < 60 or > 200
  -> snake check (distil_oi, 256 px letterbox): P(snake) >= 0.2048, else "No snake found"
  -> detector (YOLO26n) + U-Net: crop to the mask's box + 6%; no usable mask -> whole photo
  -> species classifier M5_KD on the crop and its mirror image, outputs averaged
  -> prior: species logit += 0.5 x log(training count)
  -> decision rules DR0 (thresholds fitted on calibration):
       Dangerous / Not on the WHO list, still keep away / Unknown (treat as venomous)
  -> video and live camera: a sighting starts after 3 snake frames in a row;
       the lock pools frames and holds the shown species
```

Sources: M5 report, section 1.4; `documentation/milestone 5/app-m5.md`; `results/m6/video_gate/snake_check_video.py`.

| Part | Model | Size on the phone | Laptop CPU, 1 thread | Chosen in |
|---|---|---:|---:|---|
| Snake check | EfficientNet-B0, 3 classes, distilled from BioCLIP | 8.1 MB (fp16) | 23 ms | M5 |
| Detector | YOLO26n, 1 snake class, 320 px | 9.7 MB | 7 ms | M3, retrained M4 |
| Segmenter | U-Net with MobileNetV2 encoder | 26.5 MB | 34 ms | M3, retrained M4 |
| Classifier | MobileViT-S, 256-number embedding, ArcFace species head plus genus, family and WHO heads | 20.8 MB (fp32) | 48 ms per pass, two passes | M3, trained M4, distilled M5 |
| Decision rules | DR0, 8 thresholds | in `pipeline.json` | | M3, refitted M4, M5, M6 |

Sources: M5 report, sections 7.3 and 9. The four model files are 65.1 MB in all.

### 3.2 The snake check

Why a separate snake check? The M4 gate (the detector and U-Net rule that says "no snake" when the box or mask is too weak)
called 28.3% of non-snake test photos a snake. In M5 we trained a separate check instead: EfficientNet-B0 with a
three-way head (snake, lookalike, other non-snake). A cosine loss pulls its pooled features toward BioCLIP's embedding
of the same photo (feature distillation). BioCLIP itself is 599 MB, too large for a phone; the student is 8.1 MB in
fp16. The cut is the highest P(snake) that keeps 99% of the 7,999 calibration snakes: 0.20484977503483762
(`results/m5/g4/README.md`). When the check says no snake, the phone skips the other models. We call this model
`distil_oi` in file names.

### 3.3 Detector and U-Net

The detector is YOLO26n fine-tuned to one snake class. It reached mAP@0.5 0.935 on validation, against 0.514 for an
off-the-shelf detector. The U-Net reached IoU 0.837 on 296 human-drawn Open Images masks, the best of four segmenters
(M3 report, section 2). In M4 we retrained both with 1,500 and 1,799 photos that have no snake (M4 report, section 3).
Since M5 they only find the crop; the snake check makes the snake decision.

### 3.4 The species classifier

SnakeID (M3) is MobileViT-S [5] with its classifier replaced by a 256-number embedding and four heads: species
(ArcFace [6], 184 classes, scale 30, margin 0.356), genus (69), family (13) and WHO category (3). It has 5.2 M
parameters (M4 report, Table 7). The loss is the species ArcFace loss, plus 0.3 times the genus and family losses,
plus 0.5 times the WHO loss (M4 report, section 4).

The shipped classifier, **M5_KD**, starts from M4's classifier A3. A3 was trained on all 49,782 photos, cropped to the
U-Net mask's box, with the scenery swapped half the time. M5_KD fine-tunes A3 for 5 epochs on the app's own crops,
with knowledge distillation [4] from B1 on its 62 species (weight 1, temperature 2). We keep epoch 1, selected by
validation macro-F1 (M5 report, section 1.3).

### 3.5 Mirror pass and prior

The phone runs the classifier on the crop and on its mirror image and averages every head. It then adds tau x
log(training count) to each species' logit, with tau = 0.5 fitted on calibration photos. The reason is a
mismatch: the weighted sampler flattened species frequencies during training, while real use follows
natural frequencies. The prior puts them back. No candidate for the B1 comparison (G3) passed without it (M5 report,
section 1.3).

### 3.6 Decision rules (DR0)

DR0 is our name for the decision rules that turn the classifier's outputs into a verdict. They check for danger first.
A photo is **dangerous** when any of these holds (M3 report, section 2.3; the reason names are those in
`results/m6/thresholds/m6_thresholds.json`):

| Reason | Rule | M6 threshold |
|---|---|---|
| WHO-listed mass | summed probability on WHO-listed species, at temperature 1.585, reaches theta_d | theta_d 0.0347 |
| WHO head | the WHO head's probability of Category 1 or 2 reaches theta_who | theta_who 0.0906 (switched off before M6) |
| Top species dangerous | the top species is in the danger table: 50 of the 184 classes (16 WHO-listed, 29 other vipers and elapids, 5 *Rhabdophis* keelbacks) | |
| Venomous family | vipers and elapids together reach theta_v | 0.5 |
| Dangerous genus | the likeliest genus holds a WHO-listed species | theta_genus 0.5 |

If none holds, the answer is **unknown** in two cases: the top species is unsure (below theta_conf 0.354), or the
photo is far from every species' prototype (best cosine below tau_unknown, 0.778 from M6). Otherwise it is **not on
the WHO list**. We fit the thresholds on calibration photos by raising the recall target in steps of 0.0025 until the
lower bound of WHO recall reaches the mark (M4 report, section 7.7).

On screen, "unknown" has been a red "Could be dangerous: keep away and treat it as venomous" since the end of M5, with
the SOS and first-aid button. "No snake found" is grey and says "This does not mean the area is safe"
(`documentation/milestone 5/app-m5.md`).

### 3.7 The video lock

The lock changed in every milestone. M3 showed a species when 4 of
the last 6 frames agreed; on a real clip the answer changed up to 9 times. M4 pooled every output over the last frames
with a snake and locked a species once it was confident and led the runner-up. M5 found three faults in the M4 lock:
it counted frames instead of seconds, it never expired, and the screen showed a different species from the one scored
(21 changes on screen where the notebook scored 2). The M5 lock works in seconds: window 0.5 s, margin 0.05, switch
after another species has led for 3 s, chosen from 360 settings on dev clips (M5 report, sections 1.3 and 4.3). In M6
the switch time went to 2 s and a sighting needs 3 snake frames in a row (section 6.7). Once "Dangerous" has appeared
it stays until the lock changes (M5 report, section 5.6).

### 3.8 The app

The app is written in Flutter and runs the four ONNX models with `flutter_onnxruntime` on the phone. Every number it
uses (cuts, thresholds, tau, lock settings) is read from `app/assets/model/pipeline.json`, and the app checks every
model file's SHA-256 against that file before it runs it (M5 report, section 9). The photo path's exposure fix,
resizing, model input preparation, mask processing and cropping now run in C through `dart:ffi`, using up to 4 threads. Android's NDK builds the code with CMake.
The Dart version remains as a fallback and test oracle (M4 report, section 7.10). `app/integration_test/native_exact_test.dart`
checks that the native output is byte-identical to Dart.

**Parity with the Python reference.** How do we know the phone does what the notebooks do? Golden files. 200 saved
validation decision rows go through Dart's mirror pass, prior and rules and must match the repository's
`decide.verdict`. 15 golden photos must give the same snake call, crop, top 3 species and verdict on the device. On a
Samsung Galaxy S23 FE all 15 matched, with probabilities within 0.0105 (`documentation/milestone 5/app-m5.md`).

Around the model, the app has these features (M4 report, section 10.1; M5 report, response to M4 feedback):

| Feature | What it does | Status |
|---|---|---|
| SOS | Calls 112, 108 or 102 and texts the location, through the phone's dialler and SMS app | built |
| Hospitals and map | OpenStreetMap hospitals saved for offline use; map tiles cached as you browse | built; no regional offline bundle |
| Rescuer and vet directory | Offline search by locality, type and distance over 10 numbers checked against official pages on 25 November 2026; vets kept apart from human snakebite help | built; straight-line distance only (`documentation/milestone 5/vikas-contact-ble.md`) |
| Offline Bluetooth alerts | A 20-byte alert relayed up to 2 hops, expiring after 60 minutes | built; two-phone test open |
| Street address | From the phone's geocoder, then Nominatim, cached per about 100 m and added to the SOS message | built (PR #32) |
| Live camera | Two lanes: a box on every frame, and a verdict lane | built (PR #37, #39, #44) |
| Community review | Local drafts, cached review and a backend for shared votes with role-weighted consensus | built (PR #19, #24) |
| Chat (Ask SerpentGuard) | Offline questions with source links, including questions about the last capture | built |
| Online check | Identify switch, off by default; checks a photo through the Hugging Face Space while the on-device check also runs. Uses the on-device result if the Space does not answer within 10 s | built |
| Regional names | 7 languages for 9 of the 16 WHO-listed species | partial, not yet checked by native speakers |
| AniDex | A separate tab that names 154 common animals and 335 breeds with BioCLIP 2 and a general CLIP, zero-shot; it does not feed a snake verdict | built (PR #35); "Unknown" class open (section 7) |

AniDex details are in `app/assets/anidex/README.md`. Its two encoders add about 380 MB to the app.

### 3.9 The web demo

For the course's deployment item we built a Gradio page on Hugging Face Spaces, live at
[huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard](https://huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard) (`deploy/space/README.md`). It runs the phone's photo path on Hugging Face's
free tier, with onnxruntime on the CPU, on the same ONNX files and the M6 thresholds. The snake
check differs: the page uses the fp32 copy (16.0 MB) in place of the phone's fp16 copy. The page has a "How to use" tab (what
it does, how to take a photo safely, what each verdict means, the limits and a privacy note) and a "Try it" tab with
nine preset photos (seven snakes, two non-snakes, all CC BY validation photos) and an upload box. Section 6.10 gives
its status.

## 4. Development, milestone by milestone

Each milestone kept what its evidence supported and dropped the rest. This section is the short record; the
milestone reports hold the detail.

| Milestone | Dates | What we did | What we kept | What we dropped, and why |
|---|---|---|---|---|
| M1 | to 25 Oct | Problem, literature, data plan, 8 targets, proposed architecture | Offline Android, segmentation-supervised training, "Unknown" never shown as harmless, fixed quoted safety text | 27-species scope, too narrow once data was counted |
| M2 | to 31 Oct | 121,566-photo dataset, splits by photographer, SAM masks, preprocessing, augmentation, sampler | All of it | 59,752 restricted-licence photos; SnakeCLEF and the Kaggle Indian snake set (no recorded licence) |
| M3 | to 5 Nov | Chose each stage on a 16.4% subset; tuned; first end-to-end run | MobileViT-S, ArcFace, YOLO26n box crop, DR0, fp16 export | U-Net crop (no gain then), triplet loss, the 5x danger weight, int8 (broke the model), MiniLM retrieval (over the size budget) |
| M4 | to 17 Nov | Scenery-swap arms, full training of three recipes, non-snake gate, pooled video lock, Flutter app | A3 (mask-box crop, scenery swap), M4 detector and U-Net, the app | Detail crop H2 (lost 0.045 macro-F1 on full data), snake-only input A2 (lost 0.034 macro-F1), head crops (4 of 50 right) |
| M5 | to 28 Nov | Distillation from B1, mirror pass and prior, the snake check, lock fixes, freeze, one test pass, error analysis | M5_KD, `distil_oi`, the M5 lock | `distil_oi_v2` (5.67% false snakes, worse), two-model averages (no G3 pass, double cost), int8 (broke both models) |
| M6 | 28 Nov to 10 Dec | Thresholds behind the snake check, "Unknown" cut, the app's video path measured, video rule, detector retrain, snake-check retrain, web demo, fresh-photo test | M6 thresholds, 2 s switch, 3-frame start, halves pass | Video mean rule (failed its bar), retrained detectors (extra boxes on single snakes), retrained snake check (more dev false starts) |

### 4.1 M1: framing the problem

M1 framed SerpentGuard as an offline decision-support tool and reviewed published work. Two facts from that review
shaped everything after. B1 reports 96.0% top-1 on 772 species, but 77% of its photos come from the United States and
Canada. SnakeCLEF 2023 and 2024 weight a venomous snake called harmless as the costly error (M1 report, section 2).
From this we took two rules that held to the end: top-1 alone is not enough, and the mark on safety goes on a lower
bound.

### 4.2 M2: the dataset

Most of M2's work went into two questions: which photos we may use, and how to keep related photos apart. The data
then told us three things that shaped later milestones (M2 report, section 6):

- **Background could become a shortcut.** In train, 77.8% of Category 1 photos are Indian against 33.0% of
  not-listed photos, so a model could learn "Indian scene means dangerous". This became G1, the scenery goal.
- **Most training photos are not Indian** (37.4% are), while `test` is all Indian. This is the domain gap we still
  see.
- **Snakes are often small in the frame**: at 224 px, 6.9% are under 64 px, against 2.5% at 320 px, so we use 320 px.

### 4.3 M3: choosing the models

We chose each stage on validation with one recipe and one rule: highest macro-F1 among models whose WHO recall is no
worse than cross-entropy's. Three seeds of the encoder winner spread by 0.0025, so we treat differences under 0.005 as
noise (M3 report, section 2).

| Stage | Tried | Winner and deciding number |
|---|---|---|
| Encoder | MobileNetV4-S, EfficientNet-B0, MobileViT-S | MobileViT-S, macro-F1 0.256 against 0.231 to 0.237 |
| Species head | cross-entropy, ArcFace, triplet variants, logit-adjusted | ArcFace, 0.263 against 0.2546 |
| What the classifier sees | whole photo, box crop, mask-box crop, background dimmed or removed | box crop, 0.257 to 0.311 |
| Tuning | 24 random trials over learning rate, weight decay, ArcFace margin, augmentation | learning rate explains about 89% of the spread; best setting 0.3668 on the crop |

The end-to-end run caught a train/serve skew. The app padded a single photo differently from training batches, and
its verdicts matched the training run on only 89% of photos. After the fix they matched on 98% (M3 report, section
5.3).

M3 also showed what was still wrong: WHO recall 0.948 on validation, false alarms 31.1%, and only 7.5% of
unknown-species photos flagged (target 70%). With the snake blanked out, 17.8% of correct answers stayed correct. The
model was reading the scenery.

### 4.4 M4: full training and the app

M4 attacked the scenery shortcut with training variants we called "arms", run on the subset. Pasting the snake onto
another species' scenery half the time cut the swap gap from 0.168 to 0.093 with no loss of macro-F1, and cropping to
the mask's box cut it to 0.063 (M4 report, Table 10). Removing the background entirely (arm A2) removed the shortcut
but lost 0.034 macro-F1. We trained three recipes on all 49,782 photos for 30 epochs, about 6 GPU hours each on free
Kaggle T4s, and shipped A3 by a rule written before two of the three runs finished (M4 report, section 5.2):

| | M3 model | A3 (M4) |
|---|---:|---:|
| Validation macro-F1 | 0.367 | 0.481 |
| Species at F1 0.5 (G2) | 56 | 87 |
| Swap gap (G1) | 0.168 | 0.052 |
| Non-snake test photos called a snake (G4) | 95.7% | 28.3% |

M4 also moved the pipeline into the Flutter app, with golden files tying the Dart code to the Python reference. That
move exposed a new gap: the app's front end crops differently from the crops A3 trained on, which cost 3.3 points of
top-1 on 300 photos (M4 report, section 7.7). A3 missed three goals: the B1 comparison (G3, top-1 -0.081 against B1),
non-snakes (G4) and video (G5).

### 4.5 M5: closing goals, then one test pass

M5 worked on those three goals using validation only (M5 report, section 1.3). Distillation and the prior closed the
B1 comparison (G3). The snake check brought false snakes from 27.3% to 5.17% on validation (G4). The rewritten lock
kept every dev clip at 1 change or fewer (G5). After the M4 review we also added validation loss and full checkpoint
states (model, optimizer, scheduler, scaler and RNG).

We then froze everything in `results/m5/test/FREEZE.md` at 20:35 IST on 24 November 2026, before any test photo was
opened, and scored once (section 5.2). The results are in section 6.1.

### 4.6 M6: what the test and the review left

The M5 review (28 November 2026) left us a clear list. The safety
bound still missed 0.95. No-snake video still locked onto "Dangerous". There was no "Unknown" answer. The live camera
was a small rotated 16:9 view. Multi-snake capture was not reliable. The review also noted that team members disagreed
in the meeting about which gate the app was running. M6 work, in order:

1. **28 November, after the review:** the fresh-photo test on indiansnakes.org with the M5 app pipeline (section 6.9);
   the lock's switch time from 3 s to 2 s (`results/m6/lock_switch/README.md`); PR #44, which finds a second snake by
   rerunning the detector on halves of the photo and starts a sighting only after 3 snake frames in a row.
2. **1 December, no training:** the safety refit behind the snake check, the unknown sweep, the app's video path on
   the G5 clips, and the video mean rule.
3. **1 December, Kaggle:** the detector retrain on multi-snake composites (done, not kept) and the snake-check retrain
   (done, not kept).
4. **The app and the web demo:** M6 thresholds in the app (`app/tool/m6/set_thresholds.py`), the Gradio Space (`deploy/space/`).

## 5. Evaluation method

### 5.1 Three kinds of held-out photo, and why

| Set | What it decides | Read how often |
|---|---|---|
| Calibration (7,999 photos) | Every threshold, the prior's tau, the snake check's cut, the unknown cut | As often as needed; never used to choose a model |
| Validation (17,151 photos) | Which model, which epoch, which recipe; the M6 report numbers | Many times, so every validation number is optimistic |
| Locked test (18,533 photos, 600 non-snakes, 22 new clips) | The final judgment of the frozen M5 pipeline | Once |

Why three sets and not two? A threshold fitted on the photos it is scored on looks better than it is. In M3 the box
crop's thresholds reached 0.951 recall on calibration and only 0.922 on validation (M3 report, section 2.3). That gap
is why we keep calibration and validation apart, and why the mark goes on a lower bound and not on the point estimate.

### 5.2 Freeze, then one test pass

FREEZE.md lists every model file with its SHA-256, every threshold and every command. We hashed the scoring scripts
before reading any output. Before test, the scorer had to reproduce every validation number. It first gave G2 = 82
instead of 81, because it took each species' F1 over the wrong photos; we fixed that before any test output was read.
The kernel then ran once, on Kaggle (2 x T4, 48.5 minutes), and every step passed first time (M5 report, sections 2.4
and 2.5).

### 5.3 Metrics

| Metric | What it measures | Why |
|---|---|---|
| Top-1, top-3 | share of photos whose first (or top 3) answer is right | what the user sees |
| Macro-F1 over measurable species | mean F1 over species with at least 5 photos | weighs rare species equally |
| G2 count | species with F1 at least 0.5 | coverage of the long tail |
| G3 paired difference against B1 | ours minus B1 on B1's species, photos from 2022 | B1 cannot have trained on them |
| WHO recall lower bound | 5th percentile over photographer resamples | a miss can kill, so the mark is on the bound |
| False alarms | harmless snakes (not WHO-listed, not a viper or elapid) called dangerous | the cost of caution |
| False snakes, snakes kept | non-snakes called a snake; snakes the check lets through | a check that drops snakes hurts safety |
| Scenery gap | top-1 as is minus top-1 with the scenery swapped | is the model looking at the snake |
| Changes per clip | changes of the shown species after the first answer | a flickering answer cannot be trusted |

Source: M5 report, section 3.

### 5.4 Intervals and controls

Every interval is a 95% interval from 1,000 resamples of whole photographers (seed 42), since one photographer often
uploads many photos of the same snake. Every check also comes with a negative control that must fail. If the control
passes, the check cannot tell a good model from a broken one.

On the M5 test, shuffled predictions gave a B1 comparison (G3) top-1 of -0.744, and shuffled logits gave a safety
bound of 0.378. Both failed, as they should. The video control did **not** fail: with each clip's frames shuffled, the
lock still showed at most 1 change. So the video goal (G5) tests the lock and not the classifier (M5 report, section
2.5).

M6 kept the same rule. The safety refit's control (calibration logits shuffled) gives a bound of 0.381
(`results/m6/safety/refit_snake_check_0.97.json`). The detector scorer's control finds both snakes in 0 of 300 pairs
against the wrong boxes. The video path must first reproduce the frozen M5 numbers exactly (section 6.5).

### 5.5 What M6 can claim

The test split has been scored once. If we fitted new thresholds and scored test again, it would be a second look, so
M6 does not report M6 thresholds on test. The M6 numbers are calibration fits reported on validation, plus the
indiansnakes.org photos, which are fresh.

The video clips are an exception, and we state it openly. The M6 video-path measurement re-reads the M5 G5 clips,
including the 22 test clips, to see what the app's gate changes. That is a second look at those clips. We also chose
the kinds of non-snake for the snake-check retrain from the names of the no-snake test clips that failed, so those 8
clips are no longer a clean test for that model (`results/m6/snake_check/README.md`).

## 6. Results

### 6.1 The locked test (M5, scored once)

Table 1. Goals on validation and on test (M5 report, Table 1; `results/m5/test/RESULTS.md`).

| Goal (mark) | Validation | Test | Result |
|---|---|---|---|
| G1 scenery gap (at most 0.084) | 0.055 | 0.057 | Pass |
| G2 species with F1 at least 0.5 (at least 80) | 81 of 158 | 89 of 165 | Pass |
| G3 top-1 against B1 (tied or higher) | -0.012 (-0.030 to +0.002) | -0.006 (-0.020 to +0.008) | Pass, tied |
| G3 macro-F1 against B1 (tied or higher) | +0.002 (-0.014 to +0.025) | +0.006 (-0.017 to +0.028) | Pass, tied |
| G4a non-snakes called a snake (at most 5%) | 5.17% (31 of 600) | 5.00% (30 of 600) | Pass, exactly at the mark |
| G4b snakes kept (at least 99%) | 99.20% | 99.31% | Pass |
| G5 changes per real test clip (at most 1) | at most 1 (dev clips) | at most 1 on 22 new clips, all four frame speeds | Pass (tests the lock only) |
| Safety bound behind the M4 gate (declared goal; at least 0.95) | 0.952 | **0.926** (recall 0.944) | **Fail** |
| Safety bound behind the snake check, as the app runs it (at least 0.95) | | **0.946** (recall 0.960; false alarms 22.3%) | **Fail** |

Three of the passes have no room in them. The B1 comparison (G3) is a tie. Non-snakes (G4) sit exactly on the mark,
so one more false snake would fail it. The video goal (G5) measures only the lock.

Table 2. Against baselines on the G3 slice (12,203 photos of B1's 62 species; M5 report, Table 2).

| Model | Top-1 | Macro-F1 |
|---|---:|---:|
| B1, published ViT-L, about 1.13 GB | 0.780 | 0.713 |
| Frozen M5 (20.8 MB classifier) | 0.774 | 0.719 |
| A3 (M4) on the same crops | 0.700 | 0.700 |
| Most common training species | 0.104 | 0.003 |

On all 18,533 held-out photos the frozen pipeline has top-1 0.714 and macro-F1 0.462 over 165 species, against A3's
0.666 and 0.481. M5 gained on common species and lost on rare ones. That is the prior doing what it was built to do
(M5 report, Table 3 and section 5.4).

### 6.2 What the test showed about errors

- **Close relatives.** Most species errors go to a congener. *Naja naja* is called *Ptyas mucosa* (the rat snake) on
  63 photos, and *Craspedocephalus gramineus* is called *Ahaetulla prasina* on 47. Of 147 WHO-listed photos not
  called dangerous behind the M4 gate, 61 were dropped by the gate itself (M5 report, sections 5.1 and 5.2).
- **India.** Top-1 is 0.604 on 7,109 Indian photos against 0.782 on 11,424 others. About 63% of training photos were
  taken outside India (M5 report, sections 4.5 and 5.7).
- **Blur and covering.** The mildest blur we tried (about 1.7 px) cost 11 points of top-1. With 25% of the photo
  covered, WHO recall fell to 0.599. Only rotation did no harm (M5 report, section 6.3).
- **Where the model looks.** Grad-CAM at the stride-8 stage puts more heat on the snake than its area on 71% of
  photos, and right and wrong answers look alike. So the model does look at the snake; it reads it wrong (M5 report,
  section 6.4).
- **Labels.** Could the errors be bad labels? We checked 30 photos the model calls *A. prasina* against iNaturalist's
  current community ID. All 30 labels stand, so these are model errors (M5 report, section 5.7).

### 6.3 M6: safety thresholds behind the snake check

Here is the mismatch we started from. M5's thresholds were fitted behind the M4 gate, while the app runs the snake
check. So we repeated the same search with the snake check as the gate: the target rises in steps of 0.0025 until the
calibration lower bound reaches the mark, and a WHO-listed snake the check drops counts as a miss. Models, tau and
prototypes are the frozen M5 ones; only the thresholds move (`results/m6/safety/refit_snake_check.py`). The snake
check keeps 99.01% of calibration and 99.20% of validation snakes.

We fitted two marks. Puneet chose the 0.97 bound, which has been the app's policy since the end of M5.

Table 3. Thresholds behind the snake check, validation (17,151 photos, 2,131 WHO-listed). Sources:
`results/m6/safety/refit_snake_check.json` (frozen and 0.95 rows), `refit_snake_check_0.97.json`,
`results/m6/thresholds/m6_thresholds.json`.

| | Frozen M5 thresholds | Refit, bound 0.95 | Refit, bound 0.97 | **M6** (0.97 refit + unknown cut) |
|---|---:|---:|---:|---:|
| theta_d | 0.0920 | 0.0727 | 0.0347 | 0.0347 |
| theta_who (WHO head) | off | off | 0.0906 | 0.0906 |
| tau_unknown | 0.661 | 0.661 | 0.661 | 0.778 |
| Calibration lower bound | 0.950 (0.94966) | 0.958 | 0.974 | 0.974 |
| Validation WHO recall | 0.968 (0.957 to 0.978) | 0.976 (0.966 to 0.984) | 0.988 (0.982 to 0.994) | **0.988 (0.982 to 0.994)** |
| Harmless snakes called dangerous | 22.6% | 25.0% | 33.6% | 33.6% |
| Verdicts: dangerous / not listed / unknown | 6,719 / 8,677 / 1,755 | 7,075 / 8,511 / 1,565 | 8,269 / 7,767 / 1,115 | 8,260 / 5,987 / 2,904 |
| Control: calibration logits shuffled, bound | | 0.329 | 0.381 | |

What the table tells us:

- With the frozen thresholds, the calibration bound behind the snake check is 0.9497, just under 0.95. So the M5 test
  result (0.946) was what the calibration photos already predicted.
- The 0.97 refit lowers theta_d (the WHO-listed probability mass needed to call danger) from 0.092 to 0.035 and
  switches the WHO head on. The whole validation interval now sits above 0.98.
- The price is false alarms: one in three harmless snakes is called dangerous, against one in five before. That is the
  trade the safety rule asks for, and it is the main cost a user will notice.
- These numbers are on validation. The M6 thresholds have not been scored on the locked test, and will not be.

The table gives three points. To show the whole trade-off, we swept each of the two danger signals the rules read over
every cut and drew the ROC and precision-recall curves. These are the same validation photos behind the snake check:
2,131 WHO-listed photos are the positives and 13,288 harmless snakes are the negatives. A WHO-listed snake that the
check drops counts as a miss at every cut. The rules combine several signals, so the M6 and frozen M5 rules appear as
points rather than as cuts on a single curve (`results/m6/safety/roc_pr.py`, `venomous_roc_pr.json`).

![ROC and precision-recall curves for the venomous call on validation, with the M6 and frozen M5 rules marked](../../results/m6/safety/venomous_roc_pr.png)

- The WHO-listed species mass, the signal theta_d cuts, separates the two groups well: ROC AUC 0.972, average
  precision 0.904. The WHO head is a little weaker, with AUC 0.960 and AP 0.870. With the labels shuffled, the AUC
  falls to 0.51.
- The M6 rule sits at the far end of the curve, where recall flattens out. Going from 96.8% to 98.8% recall costs 11
  more false-alarm points.
- About 14% of these photos are WHO-listed, so only 0.32 of M6's "Dangerous" calls on harmless-or-listed photos are
  WHO-listed snakes, down from 0.41 under the frozen thresholds. Precision depends on that share. Venomous snakes
  outside the WHO list are left out of both groups.

### 6.4 M6: an "Unknown" answer

DR0 already had an unfamiliarity check: "unknown" when the best cosine to a species prototype is below tau_unknown.
At M5's cut it caught little; M3 flagged 7.5% of unknown-pool photos against a 70% target. In M6 we swept the cut as
quantiles of the known calibration photos' best cosine. The 49 unknown-pool species were split in two by species. The
cut is read on the fitting half and calibration; the checking half and validation are only scored
(`results/m6/unknown/unknown_sweep.py`).

Table 4. The sweep (`results/m6/unknown/unknown_sweep.csv`). The sweep ran with the 0.95-bound refit's other
thresholds, before the switch to 0.97, so its shares differ slightly from the final rows in Table 5.

| Quantile | tau_unknown | Unseen species, checking half: named harmless | Validation: "unknown" |
|---:|---:|---:|---:|
| 0 (M5's cut) | 0.661 | 26.4% | 8.4% |
| 0.1 | 0.698 | 22.1% | 10.9% |
| 0.2 | 0.746 | 15.9% | 16.4% |
| **0.3 (chosen)** | **0.778** | **10.5%** | **21.1%** |
| 0.4 | 0.805 | 7.4% | 26.3% |
| 0.5 | 0.832 | 6.6% | 31.3% |

Puneet chose the 0.3 quantile as the balanced point. Beyond it, each step costs more known photos than it saves
unseen ones.

Table 5. What the cut does with the final thresholds, on all 451 unseen-species photos and on validation
(`results/m6/thresholds/m6_thresholds.json`, rows `refit` and `m6`; frozen and 0.95 rows from
`results/m6/safety/refit_snake_check.json`).

| | Frozen M5 | 0.95 refit | 0.97 refit | **M6** |
|---|---:|---:|---:|---:|
| Unseen species: dangerous / named harmless / unknown | 211 / 118 / 122 | 228 / 116 / 107 | 278 / 101 / 72 | **278 / 37 / 136** |
| Validation: "unknown" | 1,755 | 1,565 | 1,115 | **2,904 (16.9%)** |
| Validation WHO recall | 0.968 | 0.976 | 0.988 | **0.988** |

Can the unknown cut hurt safety? DR0 checks for danger first, so "unknown" can only replace a
harmless answer or a "dangerous" that rested on the genus check alone. `make_m6_thresholds.py` asserts that WHO recall
does not move on calibration or validation, and it does not. The cost falls on known harmless snakes: about one known
validation photo in six now gets "Unknown" (red, "treat it as venomous") instead of a species name.

**Unrelated inputs.** A photo of a person, a dog or a rope is the snake check's job, and it answers "No snake found".
The M5 golden photos include a person, rope, cat, dog and eel, all called no snake on the phone
(`documentation/milestone 5/app-m5.md`). The snake check is not perfect: 5.00% of non-snake test photos passed it in
M5, mostly caecilians, earthworms and eels.

### 6.5 M6: the app's video path

The frozen video run (G5) gated video with the M4 detector and U-Net, and all 8 no-snake test clips locked onto
"Dangerous". But the app does not run that gate. It gates with the snake check, and since PR #44 it starts a sighting
only after 3 snake frames in a row. In M6 we measured that path on the same 36 clips (8 no-snake, 28 snake) at four
frame speeds (0.1, 0.25, 0.4 and 0.8 s), so 32 no-snake runs and 112 snake runs
(`results/m6/video_gate/snake_check_video.py`). As an instrument check, the frozen arm had to reproduce the M5
records: 144 clip runs, 0 mismatches.

Table 6. Video, three arms (`results/m6/video_gate/results/summary.json`).

| | Frozen M5: M4 gate, switch 3 s | Snake check only, switch 2 s | **App: snake check, switch 2 s, 3 frames in a row** |
|---|---:|---:|---:|
| No-snake runs that ever show "Dangerous" | 32 of 32 | 32 of 32 | **24 of 32** |
| No-snake runs that ever lock a species | 32 of 32 | 24 of 32 | 18 of 32 |
| Snake runs answered | 111 of 112 | 112 of 112 | 112 of 112 |
| Snake runs with more than 1 change | 0 | 1 | 0 |
| Snake runs ending on the right species | 72 of 112 | 79 of 112 | 79 of 112 |
| Median first answer | 1.6 s | 1.6 s | 3.2 s |

The app's path fixes the eagle and monitor clips. Six no-snake clips still reach "Dangerous": a
chameleon, a river scene, eels, a slug, a glass lizard and a slow-worm. The snake check passes 40 to 90% of their
frames (`results/m6/video_gate/results/frames.csv`; `results/m6/snake_check/README.md`). The waiting costs about 1.6 s
before the first answer. These clips were scored in M5, so this is a second look at them (section 5.5).

### 6.6 M6: a video rule that failed

If single frames fool the snake check, would an average over time help? We tried one more filter on video: a frame
counts as a snake only if the mean P(snake) over the last few frames also reaches a cut. We fixed the selection rule
before reading any result: keep at least 99% of the dev snake clips that start a sighting with the rule off, at every
frame speed, with the median start at most 1 s later, and pick the setting with the fewest dev no-snake starts
(`results/m6/video_rule/tune_video_rule.py`). It was tuned on 1,007 dev clips (404 snake, 603 no-snake) and never
touched a test clip.

Table 7. Dev clips (`results/m6/video_rule/results/dev_grid.csv`, `chosen.json`). Snake clips kept is the share of
those that start with the rule off.

| Setting | Snake clips kept, worst of 4 speeds | No-snake clips that start, at 0.1 / 0.25 / 0.4 / 0.8 s |
|---|---:|---|
| Rule off | 100% | 134 / 118 / 110 / 91 |
| Window 0.5 s, cut 0.3 (mildest) | 97.4% | 121 / 104 / 101 / 81 |
| Window 0.5 s, cut 0.7 (strictest) | 78.4% | 73 / 62 / 57 / 48 |

None of the 15 settings passes. Even the mildest loses more than 1% of snake clips. The strictest blocks about half of
the no-snake starts but loses about a fifth of snake clips, which is a safety cost. The rule is off and not in the app.

What we learnt: in these clips, a no-snake frame and a snake frame overlap on P(snake) itself, so averaging it over
time does not separate them. A better snake check has to.

### 6.7 M6: several snakes at once

**Where it stands.** The app names each snake it boxes, in photos and in video, and every result tells the user it can
miss one. Its limit is the detector. When two snakes sit apart, the app finds both in 90 of 300 validation pairs. When
real snakes touch, cross or hide one another, it boxes every snake in 1 of 55 photos (46 of 140 snakes). So the app
handles a second snake in view, not a tangle of snakes. This is the scope we ship with.

**What ships.**

- **The halves pass (PR #44).** The M4 detector, at 320 px, merges two snakes side by side into one low-scoring box.
  When the top box is unsure, the app reruns the detector on the two halves of the photo. On 300 validation pairs (two
  validation photos joined side by side or stacked), both snakes are found in 90, up from 42, with no new extra boxes:
  1 of 1,000 one-snake photos and 0 of 600 non-snakes get 2 or more (`results/m6/detector/README.md`). About 70% of
  pairs still lose one snake.
- **A name for each snake.** Naming a snake from its own detector box works about as well as from the mask crop:
  top-1 0.747 against 0.730 on 600 validation photos, and the two agree on right or wrong for 92%
  (`results/m6/multi_snake/box_crop_accuracy.json`).
- **A lock for each snake in video.** Every boxed snake gets its own track and its own video lock, so two snakes keep
  two names and a snake that arrives later is named from scratch (`app/lib/inference/snake_tracks.dart`). Unit tests
  cover this (`app/test/snake_tracks_test.dart`); it is unmeasured on real clips with several snakes, and it can only
  follow snakes the detector boxes.
- **Switching to a new snake.** After the review the lock was judged too slow to move to a new snake. On dev clips, a
  2 s switch keeps every clip at 1 change or fewer, switches on 16 of 16 joined-clip pairs (15 of 16 at 3 s), and
  shows the new snake 2.8 s into the second clip against 4.0 s (`results/m6/lock_switch/README.md`). A 1 s switch broke
  the change rule on one clip. The app uses 2 s from M6.
- **A note on every result:** "The app can miss a snake that touches or hides behind another. If you see more,
  photograph each one on its own." (`app/lib/screens/result_screen.dart`).

**How we measure it on real photos.** A joined pair is two one-snake photos side by side, with a seam between the
snakes. Real groups touch, cross and hide one another, so we also score every detector on 55 Open Images photos with
2 to 5 snakes boxed by people (140 snakes; group and drawing boxes left out), plus 500 one-snake Open Images photos for
extra boxes. A box counts for one snake only, at IoU 0.3 or more. As a control, each photo's boxes are also scored
against the next photo's snakes, and that must find almost nothing (`results/m6/detector/score_real.py`). The box rule
is not what loses snakes: keeping every box the detector outputs, with no merging, still reaches at most 54 (M4) and
74 (n640) of 140.

**Three detector retrains, each against a mark set before it ran.** Each had to box more snakes without adding boxes
where there is one snake or none (`results/m6/detector/README.md`). None met the mark, so the M4 detector stays. Each
taught us something about the data.

Table 8. Validation, with the app's halves pass.

| | M4 detector | n320 | n640 |
|---|---:|---:|---:|
| Pairs with both snakes found, of 300 | 90 | 128 | 139 |
| One-snake photos with 2 or more boxes, of 1,000 | 1 | 17 | 18 |
| One-snake photos with no box, of 1,000 | 77 | 81 | 56 |
| Non-snakes with 2 or more boxes, of 600 | 0 | 9 | 5 |
| Control: pairs "found" against the wrong boxes | 0 | 0 | 0 |

Table 9. Real photos, with the app's box rule (`results/m6/detector/score_real.json`).

| | M4 detector | n640 | n640v2 | s640v2 | n640v3 |
|---|---:|---:|---:|---:|---:|
| Snakes boxed, of 140 | 46 | 58 | 57 | 55 | 61 |
| Photos with every snake boxed, of 55 | 1 | 6 | 6 | 4 | 8 |
| One-snake photos with 2 or more boxes, of 500 | 1 | 11 | 12 | 8 | 14 |
| One-snake photos with no box, of 500 | 40 | 17 | 37 | 27 | 27 |
| Control: photos "all found" against the wrong boxes | 0 | 0 | 0 | 0 | 0 |

- **v1: pasted pairs (n320, n640).** YOLO26n with 4,000 multi-snake composites added to the M4 recipe: snakes cut out
  with their SAM masks and pasted onto training photos, half of them touching or crossing, from training photographers
  only (`summary_n320.json`, `summary_n640.json`). Pairs found rose to 128 and 139 of 300 (Table 8), but the new
  detectors also drew a second box on one snake or on none: cracks, a glove, a leaf, a branch, a bracelet, a pipe. A
  minimum score on second boxes, fitted on half of each set and checked on the other, removes those boxes and the
  extra pairs with them: n320 38, n640 17, M4 46 of 158 (`second_box_cut.json`). Checking each extra box with the
  snake check on its crop, or with the U-Net mask, did the same (`verify_boxes.json`, `verify_boxes_mask.json`). One
  gain is real: n640 misses fewer single snakes (31 against M4's 44 of 520 on the checking half). Our photos are at
  most 500 px on the long side, though, so training at 640 px only upscales them.
- **v2: more pasted pairs and harder backgrounds (n640v2, s640v2).** 8,000 composites, and the snake check's junk
  photos (water, ground, patterns, screens, lizards, slugs) as backgrounds. Joined pairs rose to 172 of 300, but real
  photos did not move (57 of 140), and the extra boxes stayed (12 of 500). What pasted snakes teach does not carry over
  to real groups.
- **v3: real photos boxed by the team (n640v3).** Our training data had almost no real photo with several snakes boxed
  one by one: Grounding DINO's two-box photos are mostly a snake and its own head. So the four of us set out to box about 1,600
  CC-licensed iNaturalist photos whose description mentions a group, of which about 1 in 5 shows two or more snakes
  (`results/m6/detector/labelling/`). We tried a model as the
  labeller first: on 20 Open Images photos, Claude Opus boxed 33 of 43 snakes right and gave the right count in 15 of
  20, short of the 90% we wanted for training labels. Two of the four packs of about 400 photos came back, which gave
  79 usable photos with 172 snakes, a quarter of the planned weight. v3 boxes 61 of 140 real snakes, the most of any
  detector and past the mark of 58, and every snake in 8 of 55 photos. Extra boxes stayed above the mark: 14 of 500
  real one-snake photos (mark 5), 19 of 1,000 validation one-snake photos (mark 3), 3 of 600 validation non-snakes
  (mark 1). Controls 0. How far a second seed moves these counts is unmeasured, so +3 snakes is a direction, not a
  proven gain. Training took 77 min on a T4, 96 min in all.

**What would close it.** Real boxed photos are the only change that moved real groups. The next step is the other two
packs (about 80 more photos at the same yield), one seed rerun to measure how far the counts move on their own, and the
same mark. The extra boxes on single snakes are the open problem: no recipe we tried has removed them without losing
the second snakes too.

### 6.8 M6: the snake-check retrain

The no-snake video failures are kinds of photo the snake check has never seen. In M5, more of the kinds it already knew
did not help (`distil_oi_v2` got 5.67%). So we built `distil_oi_v3`: `distil_oi` exactly, with 3,186 photos of seven
new kinds added to the "other" class (section 2.5), about 7% of training draws. A shuffled-label control runs beside
it. We fixed the recipe and the decision rule before any run (`results/m6/snake_check/README.md`).

`distil_oi_v3` replaces `distil_oi` only if all four hold:

1. The shuffled control calls at least 90% of validation non-snakes a snake.
2. At least 99.0% of the 17,151 validation snakes are kept, with the cut fitted on calibration.
3. At most 31 of the 600 validation non-snakes are called a snake (two seeds of `distil_oi` gave 31 and 32).
4. At every frame speed, fewer of the 603 dev no-snake clips start a sighting than `distil_oi`'s 134 / 118 / 110 / 91,
   and at most 4 fewer of the 404 dev snake clips start one than its 375 / 367 / 358 / 343.

Result (`results/m6/snake_check/results/decision.json`): rules 1 to 3 pass and rule 4 fails, so `distil_oi` stays.

| Check | `distil_oi` (M5) | `distil_oi_v3` | Rule |
|---|---|---|---|
| Shuffled control, validation non-snakes called a snake | 98.5% (M5 control) | 98.7% (592 of 600) | 1: pass |
| Validation snakes kept (cut on calibration) | 99.20% | 99.27% (cut 0.160) | 2: pass |
| Validation non-snakes called a snake (of 600) | 31 | 31 | 3: pass |
| Dev no-snake clips starting a sighting (of 603), at 0.1 / 0.25 / 0.4 / 0.8 s | 134 / 118 / 110 / 91 | 147 / 125 / 121 / 101 | 4: fail |
| Dev snake clips starting a sighting (of 404) | 375 / 367 / 358 / 343 | 378 / 372 / 371 / 360 | |

The new kinds did not make the check stricter. Its cut fell from 0.205 to 0.160 to keep 99% of calibration snakes,
which is what happened to `distil_oi_v2` in M5. Our reading of why: when the model is less sure about snakes in
similar settings (vine snakes among leaves, water snakes), the cut drops and more lookalike frames pass. Per category,
validation lookalikes barely moved (caecilians 30%, eels 17.5%, legless lizards 15%). The no-snake video problem stays
open. The next step is real no-snake video for training and tuning, not more still photos.

### 6.9 Fresh photos: indiansnakes.org

The test split comes from iNaturalist, like the training photos, and the M5 live demo on internet images went worse
than test. So after the M5 review we ran the
app's pipeline on the species pages of indiansnakes.org, the website of the Indian Snakebite Initiative [7]. Of its
266 species, 160 are among our classes. Taking up to 4 photos each gave 478 scored photos (one file could not be
decoded). None is within 4 pHash bits of any of our 121,566 photos; the closest is 6 bits away
(`results/m6/indiansnakes/README.md`).

This ran on 28 November with the app's thresholds of that day: the M5 classifier and snake check, with the stricter
post-test refit behind the M4 gate (theta_d 0.0394), not the M6 thresholds (`app/assets/model/pipeline.json` before
M6).

Table 10. indiansnakes.org, 478 photos of 160 species; intervals from 1,000 resamples of whole species
(`results/m6/indiansnakes/site_summary.json`, `README.md`).

| Measure | indiansnakes.org | Locked test, for comparison |
|---|---:|---:|
| Snake check says "snake" | 99.6% | 99.3% |
| Top-1 species | 57.5% (51.5 to 64.0%) | 60.4% on the test's Indian photos |
| Top-3 species | 78.7% (73.9 to 83.6%) | |
| WHO-listed photos called dangerous | 54 of 55 (98.2%) | 94.4% (frozen thresholds) |
| Harmless photos called dangerous | 14.8% of 338 (10.8 to 19.2%) | 21.6% (frozen thresholds) |

The "Big Four" (spectacled cobra, Russell's viper, common krait, saw-scaled viper) and the king cobra were called
dangerous on all 20 photos and named right on 18. The two misnamed photos got a lookalike and were still called
dangerous. The one WHO-listed photo missed, a Levantine viper, got "could be dangerous".

So species naming on Indian snakes is about 6 in 10 on this source too, close to the test's Indian photos. The drop
the reviewers saw on random internet images is not explained by this source. One caution: the comparison column uses
other thresholds, so only the top-1 row compares like with like.

### 6.10 The app and deployment

**App with M6 thresholds** (`app/tool/m6/set_thresholds.py`). `pipeline.json` now holds the M6 thresholds, with the
frozen M5 set kept beside them. The tool refuses to write if the thresholds were fitted for a different snake check
cut or prior tau. We regenerated the golden decisions: of the 200 rows, none that was "dangerous" became "not on the
WHO list". M6 thresholds `flutter test` run: 166 passed, 3 skipped.

**Speed and size on a phone** (Samsung Galaxy S23 FE, measured by Manas Rastogi in M5; M5 report, section 7.3):

| What | Time | Peak memory |
|---|---:|---:|
| One 1600 x 2133 photo, full pipeline with the mirror pass | 2,470 ms | 631 MB |
| Live camera, box lane per frame | 50 ms | |
| Live camera, verdict lane per frame | 655 ms | |

Where did the M5 photo time go? About 63% was Dart pixel work (exposure fix and crop), not the models. The model
files are 65.1 MB against the M1 budget of 25 to 30 MB; with all four in fp16 they would be 36.9 MB (M5 report,
section 9). int8 broke both the classifier and the snake check, so we do not use it.

**Native photo preprocessing (Manas).** Exposure fix, resizing, model input preparation, mask processing and cropping
now run in C through `dart:ffi`, on up to 4 threads, built by the Android NDK with CMake. Dart remains the fallback and the test oracle; the native output is
byte-identical (`app/integration_test/native_exact_test.dart`). Its time on the phone is not measured yet; the
benchmark script is `app/tool/m6/run_phone_benchmarks.ps1`. The M5 times were photo 2.5 s and live verdict 655 ms on
the S23 FE.

**Offline chat (Manas).** BM25 keyword search uses a bundled 2.17 MB knowledge pack with 1,098 passages from
guidelines and species pages. Its Dart port is checked against Python outputs by `app/test/chat_golden_test.dart`.
Gemma 4 E2B is an optional one-time download of 2,588,147,712 bytes, about 2.6 GB; it adds 0 MB until downloaded.
The arm64 release app is 138 MB, up from 113 MB before chat. Unused plugin libraries are excluded; otherwise it would be 248.7 MB.

The retrieval evaluation used 38 questions and the routing evaluation used 22 cases (`data/rag/evals/`). BM25, the
retriever used in the app, had recall@5 of 1.000; emergency routing was correct on 22 of 22 cases (`results/rag/retrieval.json`,
`results/rag/routing.json`). The checked end-to-end evaluation used 45 questions per generator, measured on a laptop
through Ollama, not on the phone (`results/rag/e2e-*.json`). The answer checks and fallbacks here describe the checked
pipeline; the app's Safety check is off by default.

| Generator | Accepted-answer rate | Fallback rate | Answers with unsafe text | Median latency |
|---|---:|---:|---:|---:|
| Gemma 4 E2B | 94.7% | 4.4% | 0 | 2,827 ms |
| Qwen 3.5 2B | 94.7% | 4.4% | 0 | 9,031 ms |
| LFM3 1.7B | 84.2% | 17.8% | 0 | 4,560 ms |

Gemma 4 E2B was chosen because it matched Qwen's accepted-answer and fallback rates, had the lowest median latency
of these runs, and runs on the phone (`app/lib/chat/model_manager.dart`).

The following early GPU measurements were made on a Samsung Galaxy S23 FE on 13 December 2026. The phone was charging
at about 11% battery and was warm, which limits how representative these timings are. The timing tool is
`app/tool/chat/phone_chat_timing.py`.

| What | First words on screen | Complete answer |
|---|---:|---:|
| Model load and GPU warm-up when the chat opens | | 10.8 s |
| First question after opening the chat (572 characters) | 10.1 s | 33.9 s |
| Same, before the warm-up was added | 32.7 s | 47.5 s |
| Follow-up question, model already loaded (311 characters) | 5.1 s | 13.9 s |

On 13 December 2026, `flutter test` had 254 passed and 3 skipped, and `flutter analyze` was clean.

**Full-screen 9:16 live camera (Jayesh, PR #49).** The preview now takes the camera's ratio in the phone's own
orientation (9:16 when held upright, the sensor ratio in landscape) and fills the screen with `BoxFit.cover`. The snake
boxes are drawn inside the same fitted preview, so they move and crop with it (`_buildFullScreenPreview` in
`app/lib/screens/live_review_screen.dart`). `flutter analyze` and the app tests pass on the merged code; the phone it
was checked on was not recorded.

**Vikas: manual two-phone nearby-alert check.** Vikas reports that an alert sent from one Android phone appeared on
the other within 10 seconds. The sender result, receiving-phone notification and received-alert list are shown below.
The app displayed 30 m north in the notification and 60 m northeast in the alert list; these are changing app
estimates, not a separately measured phone-to-phone distance. The screenshots show both phones with nearby alerts
enabled and the receiving phone's pass-alerts toggle on. They support one-hop delivery; they do not demonstrate a
third-phone relay. Phone models, Android versions and test date were not recorded. This is a Bluetooth nearby snake
alert test, not a test of the separate SMS/call SOS flow.

The supplied screenshots have been copied for this report with the third-party name and face, and the street-level
address, blurred or covered:

![Sender phone result used to start the nearby-alert test](evidence/vikas/two_phone_01_sender_result.png)

![Receiving phone notification for an alert sent from another phone](evidence/vikas/two_phone_02_received_notification.png)

![Nearby-alert screen showing the received report and relay setting](evidence/vikas/two_phone_03_received_alert_list.png)

**The web demo** ([huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard](https://huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard), code in `deploy/space/`). 15 tests pass (the
engine against the reference pipeline and `decide.py`), and we checked it in a browser at 1280 and 375 px wide. The
model files are not in git. The Space downloads them at start-up from the repository's `m6-space-models` release,
`fetch_models.py` checks each SHA-256, and the page refuses to start on a wrong file. On the live page the cobra
preset gives "Dangerous" with the spectacled cobra first (59%), and the dog preset gives "No snake found".

One quirk of hosting: the free tier Hugging Face gave this account is ZeroGPU, which only starts an app that marks a
function for its GPU. So the check is marked that way. It still runs on the CPU, and a visitor's daily ZeroGPU
allowance limits how many checks they can run.

## 7. Challenges and how we resolved them

Most of these problems showed up in one milestone and were fixed, or only partly fixed, in a later one. The last
column says where each one stands now.

| Challenge | How it showed up | What we did | Where it stands |
|---|---|---|---|
| The model read the scenery | M2: dangerous species are mostly Indian photos; M3: 17.8% of right answers stayed right with the snake blanked; swap gap 0.168 | Scenery swap in training and the mask-box crop (M4) | Gap 0.052 on validation, 0.057 on test (G1 met) |
| Non-snakes called a snake | M3's front end called 95.7% of non-snakes a snake; M4's gate 28.3% | Non-snake set and retrained gate (M4); a separate snake check distilled from BioCLIP (M5) | 5.00% on test, exactly at the mark; the M6 retrain did not improve it |
| Safety bound under 0.95 | M3 0.948 on validation; M5 test 0.926 and 0.946 | Refit behind the snake check at a 0.97 bound (M6) | Validation 0.988; false alarms 33.6%; not scored on test |
| The app and the report used different gates | The M5 safety goal was declared behind the M4 gate, while the app runs the snake check; members disagreed at the review on which was running | M5 report states which number is the app's; M6 fits thresholds behind the gate the app runs, and `set_thresholds.py` refuses a mismatched cut or tau | Closed for thresholds; the team's shared understanding is checked at the rehearsal |
| Train/serve skew | M3: app padding differed (89% match); M4: app crops differ from training crops (3.3 points); M4: Flutter's image decoder gave different pixels | Pad the same way everywhere; fine-tune on the app's crops (M5_KD); decode with `BitmapFactory`; golden files on the device | 15 of 15 golden photos match on the S23 FE |
| A stale model on the phone | A3 and M5_KD files have the same size, so a phone with an M4 build kept A3 after an update | The app checks every model's SHA-256 before running it | Closed |
| The video lock flickered and never expired | M3 vote: 9 changes on a clip; M4 lock: 2 changes, counted frames, showed another species than the one scored | Rewritten in seconds with expiry, tuned on dev clips (M5); switch 2 s (M6) | At most 1 change on all test clips; G5 tests the lock only |
| No-snake video shows "Dangerous" | All 8 no-snake test clips in M5 | Snake check on video and 3 frames in a row (M6); a mean rule (failed); snake-check retrain (not kept) | 24 of 32 runs still show "Dangerous" |
| Several snakes in one photo | The 320 px detector merges two snakes into one box | Halves pass (90 of 300 pairs, from 42); a name and a video lock per snake; a warning on every result. Three retrains not kept (6.7) | Real photos of touching snakes: 46 of 140 snakes boxed, every snake in 1 of 55 |
| No "Unknown" for unseen species | M3: 7.5% of unknown-pool photos flagged | Unknown cut swept on half the unseen species and calibration (M6) | 37 of 451 unseen photos named harmless; 1 in 6 known photos "Unknown" |
| int8 broke the models | M3: 8 to 9% top-1 agreement; M5: top-1 0.214 and 16.8% snakes kept | Ship fp16 or fp32 | Models 65.1 MB, over budget |
| Free GPU only | Kaggle T4s, 12-hour sessions, about 6 h per full run | Runs spread over three or four accounts; one seed per recipe in M4 | Seed spread measured in M3 (0.0014 to 0.0137) |

### 7.1 What M6 ruled out

Four M6 findings tell the next team where not to look:

- **Averaging P(snake) over time does not stop no-snake video.** Every setting lost more than 1% of snake clips before
  it blocked much (section 6.6).
- **Joined pairs are not real groups.** Pasted snakes raised the joined validation pairs from 139 to 172 of 300 and
  left real multi-snake photos where they were (57 of 140 snakes against 58). A test built from our own photos can
  reward what real use never sees. Only real boxed photos moved real groups (61 of 140), and every recipe that found
  more second snakes also drew more boxes on single ones (section 6.7).
- **New kinds of still photo do not make the snake check stricter.** The retrained check kept its validation numbers,
  but its cut fell and more dev no-snake clips started a sighting (section 6.8).
- **Fixing thresholds does not fix the classifier.** The 0.97 refit meets the safety bound on validation only by
  calling one harmless snake in three dangerous. The M3 report already found that every decision rule lies on one
  recall against false-alarm curve (M3 report, section 2.3). A threshold can only move along that curve; it cannot
  move the curve.

### 7.2 Open items from the reviews

| Item | Owner | Status |
|---|---|---|
| "Unknown" class in AniDex | Jayesh Bansal | Done (PR #49), see the block below |
| What replaced the 3.5 GB Gemma model, and the chat's deployed size | Manas Rastogi | Answered: see the block below |
| Live camera demo video | Manas Rastogi, Jayesh Bansal | Open |
| Regional names for 175 of 184 species; native-speaker check | team | Open |
| Named individual snake-handler contacts and verified local responder pins for Farrukhabad | Vikas | Open; official forest-office referral and state helpline added, but the checked UP rescuer portal exposes registration rather than a public searchable roster. Phone availability and service coverage have not been confirmed by call; no office pin is published in the source |
| Sign-off rows | each member | Done: all four signed (section at the end) |
| Appendix A rows for M5 and M6 | Manas Rastogi | Done (Appendix A) |

The contact bundle uses the [UP Forest Department wildlife-conflict helpline](https://upforest.org/WLMS/home/Default.aspx),
the [Farrukhabad district directory](https://farrukhabad.nic.in/directory/) for the DFO office, and the
[UP Snakebite Mitigation rescuer-registration page](https://rahat.up.nic.in/sbms/save_rescuer.php). That registration
page does not expose a public roster of named local handlers. The district office number is a referral point; it is
not represented as a personally verified snake expert or a map-pinned responder.

**AniDex "Unknown" (Jayesh, PR #49).** A scan now counts as a known animal only when two things hold: the top
species score is at least 50%, and the photo's closest match to any catalog label has cosine similarity at least 0.66
(`min_cosine`). The second rule was added because the softmax score alone can pass 50% on a person or an object. An
unknown scan stops there: no breed guess is made and nothing is saved. A unit test checks that an out-of-catalog
embedding is rejected even when its softmax score is high (`app/test/anidex_test.dart`). It has not been measured on
a set of real photos of people and non-animals.

**The chat is in the app, offline.** Gemma 4 E2B is an optional one-time download of about 2.6 GB, not part of the
APK. It adds 0 MB until downloaded; the download can resume and is checked by SHA-256. The arm64 release app is
138 MB, compared with 113 MB before chat. Without the model, chat gives quoted extracts from its bundled sources.
Every photo, video or live-camera result is saved as the last capture, and the chat starts about that snake ("Ask
about this snake" on a photo result); the user can remove it. Answers stream with numbered links to source passages. The Safety check switch in the history
drawer is off by default; when on, it checks completed answers for citations, unsafe advice, medicine doses and
support from the sources, and removes failing sentences or replaces the answer with extracts. Bite questions show
first aid and an SOS button at once. The red SOS bar stays visible at the top of chat. The chat evaluation is in section 6.10.

## 8. Limitations and ethics

**Not medical advice.** The app gives a verdict a person may act on after a bite. Every verdict screen says it cannot
replace medical care, and that anyone bitten should go to hospital whatever the app says. "Not on the WHO list" never
means "safe": on test, 60 WHO-listed photos got that verdict (M5 report, section 7.7). False alarms have a cost too. A
"Dangerous" label can get a harmless snake killed, and with the M6 thresholds one harmless snake in three is called
dangerous.

**Safety is unproven on test.** The only test result for safety is a failure (0.926, and 0.946 as the app ran). The M6
refit meets the bound on validation, and validation also chose the models. To claim the bound, we would need a new
locked test.

**Bias toward common species and non-Indian photos.** Species with 5 to 19 held-out photos average F1 0.269, against
0.708 for species with 100 or more (M5 report, section 5.4). Indian photos score 18 points lower in top-1 than
others, and the app's users are in India. So the headline top-1 of 0.714 overstates what they will see.

**Narrow device testing.** Latency, memory and the on-device golden photos were measured on one phone, a Galaxy S23
FE, not on a mid-range phone. Battery use and heat are unmeasured (M5 report, section 7.6).

**Chat limits.** The small model can be wrong, and answers are unchecked when Safety check is off. English is the
tested language, timings are from one phone, and the optional model needs about 2.6 GB of free storage.

**Size.** 65.1 MB of models, plus about 380 MB for AniDex's encoders (`app/assets/anidex/README.md`), against the M1
budget of 25 to 30 MB for the snake models.

**Licences.** Most photos are CC BY-NC: fine for a course project, but to be checked before any commercial use. The
WHO guideline is "All rights reserved". We store only passage ids and page numbers, and shipping its text needs WHO's
permission (M3 report, section 7). The indiansnakes.org photos and some video clips cannot be shown publicly.

**Privacy.** The web demo uses an uploaded photo only to answer, and asks users not to upload photos of people
(`deploy/space/how_to_use.md`). Community review shares a sighting only after the user confirms, with a separate
choice about training consent (M4 report, section 10.2). The optional Check online switch is off by default; when enabled, it uploads the photo to the project's Hugging Face Space.

**What we would do next.** Three items from this report decide the next move. No-snake video needs real no-snake
video for training and tuning, not more still photos (section 6.8). The safety bound needs a new locked test before
anyone can claim it (above). And the 640 px detector misses fewer single snakes (section 6.7), which we noted but did
not follow up.

## 9. Tools and reproducibility

**Tools.**

| Area | Tools |
|---|---|
| Data | iNaturalist API and open-data bucket; Open Images V7; Grounding DINO and SAM 2.1 for masks; pHash and SHA-1 for duplicates |
| Training | PyTorch 2.11, timm 1.0.31, Ultralytics 8.4.202, segmentation-models-pytorch 0.6.0, albumentations 2.0.8, Optuna, on free Kaggle T4 GPUs |
| Evaluation | NumPy, pandas, scikit-learn 1.9.1, ONNX Runtime 1.31.1; Python 3.12 on a laptop with `requirements-m3.txt` |
| App | Flutter, Dart, `flutter_onnxruntime` 1.9.0, SQLite, OpenStreetMap |
| Demo | Gradio 6.32.0 on Hugging Face Spaces |
| Teachers | B1 (distillation into the classifier), BioCLIP (distillation into the snake check), BioCLIP 2 and OpenCLIP (AniDex) |

Sources: M3 report, section 8; M5 report, section 2.4; `deploy/space/README.md`.

**Reproducing.** Each data step is one notebook that reads named inputs and saves a private Kaggle dataset, so any
step reruns alone (M2 report, section 3). Every random choice uses a fixed seed. FREEZE.md records every frozen
model's SHA-256 and every command, and `results/m5/check_numbers.py` rechecks the M5 headline numbers against the
result files on a laptop. Each M6 script's docstring states its method, its inputs and its control. The Python
reference (`app/tool/m5/reference_m5.py`) and the golden files tie the app, the Space and the notebooks to one
pipeline.

**Developer guide:** [`documentation/developer-guide.md`](../developer-guide.md) covers setup, dependencies, how
each model is rebuilt and where it lands, the app build and the parity check.

## 10. Team contributions

This table comes from the M2 to M4 reports' team tables, the M5 report's open-items table and Appendix A, and the
weekly work contribution log. Each member wrote their own M6 entry.

| Member | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| Jayesh Bansal (team lead) | Project report: literature review, editing and checking | Coordination and distributing the work | | The Flutter app (PR #21); the model in the app, video check, live-camera adapter, regional names (PR #25) | Boxes, street addresses, live video, background image work, release-build fix (PR #32); every snake named in live camera (PR #39); AniDex (PR #35) | Full-screen 9:16 live camera with aligned boxes, AniDex unknown-species gating and card UI, user guide (PR #49) |
| Vikas | Presentation | Preprocessing pipeline (notebook 06), presentation, help with the analysis | Presentation | Community backend and notebook 26 (PR #19); SQLite drafts, cached review, sync, live-camera screen (PR #24); bundle verification; retrieval experiment; M4 deck | Offline rescuer and vet directory; Bluetooth radio check (`vikas-contact-ble.md`) | Farrukhabad forest-office referral; two-phone nearby-alert evidence (<10 s reported); contact-radius fix and tests; M6 evidence/report update |
| Puneet Bajaj (milestone lead, M2 to M5) | Repository setup; feasibility and data check; report sections 1, 3, 5, 6, 7 and 9 and the references; data samples and output mockups | Data collection, cleaning, splits, licence filter, Kaggle datasets, mask pipeline, notebooks 01 to 05 and 07 | Subset, model and training code, baselines, front end, ablations and tuning, decision layer, retrieval, robustness, export, end-to-end pipeline, report and deck | Goals G1 to G5, background arms, non-snake set and gate, full training, head pilot and detail crop, video lock, model bundle, safety refit for the app's front end | G3, G4 and G5 work (distillation from B1, mirror pass and prior, the snake check, the lock in seconds); the freeze and the locked test; error analysis, robustness, Grad-CAM and compression; the M5 pipeline in the app; M5 report | Safety refit behind the snake check, the "Unknown" cut, the app's video path, video rule, snake-check and detector retrains, indiansnakes.org test, ROC and PR curves, M6 thresholds in the app; Hugging Face web demo and community voting backend deployed; final report, developer guide and non-technical report |
| Manas Rastogi | Lookalike species pairs: iNaturalist confusion counts and distinguishing features (report section 3.6) | Exploratory analysis; extra-source research; first versions of notebooks 08 and 09 | | Startup screen, launcher branding, CameraX fix (PRs #22, #28) | Live camera on the M5 path (PR #37); phone latency, memory and golden photos on the S23 FE | Offline chat linked to camera results, streaming and Safety check; native photo path and optional online check; phone measurements; M6 documents |

Kaggle runs used several members' accounts; the account owner is not the author of the run (M4 report, section 10).
Weekly detail is in `work-contribution-log.md`.

## Appendix A: AI usage

The course policy asks for the tools used, the significant prompts with the action taken, and how the output was
checked. The M5 rows are carried over from the M5 report, Appendix A. Each member wrote their own M6 row.

| Member | Milestone | Tool | Prompt (paraphrased) | Action taken | Verification |
|---|---|---|---|---|---|
| Jayesh Bansal | M5 | Claude Code (Anthropic) | The release APK closes while it checks a photo; find why, then debug and audit the whole app | Found that release shrinking (R8) removed ONNX Runtime classes the native code calls, and added keep rules. Replaced the hospital index's SQLite R-tree, which Android's SQLite lacks, with an indexed table. Other audit fixes are in PR #32 | Release APK run on the Android emulator on photos, video and the live camera; `flutter test` passes; the 200 golden decisions and 5 golden photos still match the Python reference |
| Jayesh Bansal | M5 | Claude Code (Anthropic) | Draw the snake's box on photos and video, show a street address instead of coordinates, show the video frames as they are checked instead of a progress bar, and give the app a less generic design | Box from the detector drawn on the result, live camera and video screens; address from the phone's geocoder, then Nominatim, cached per about 100 m and added to the SOS message; video screen shows each checked frame with its box, then plays the clip back with a timeline; new theme and home screen (PR #32) | Unit tests for the box mapping and address parsing; every screen checked on the emulator. The live camera box is not yet tested on a real snake |
| Vikas | M5 | Codex (OpenAI) | Fetch current team changes; work only on my rescuer/vet search, Bluetooth test preparation, AI entry and acknowledgment; preserve other members' work | Integrated the sourced offline contact directory with locality/type/distance search and cache; separated animal hospitals from human snakebite help; added an isolated BLE hardware probe using ST test packets rejected by production receivers and documented one-phone versus two-phone evidence | Inspected merged PR #32 and the current M5 branch; checked public contact pages and metadata, added search/cache/SOS tests and queried ADB (no devices attached). Current-branch Kaggle check: six targeted tests passed and static analysis was clean, including the BLE probe. Observed eight exact nRF-to-Windows BLE advertisement reports in thirty seconds on 28 Nov; no SerpentGuard phone-to-phone delivery, phone latency/RAM or model evaluation result is claimed |
| Puneet Bajaj | M5 | Claude Code (Anthropic) | Build and run the G3, G4 and G5 work on validation (distillation from B1, the snake check, the lock in seconds), write the freeze record and the scorer, run the error analysis and robustness checks, and draft the M5 report | Code, Kaggle runs and report text in PRs #33, #38, #39 and #41 | Each pass mark written before its run; the scorer had to reproduce every validation number before the one test pass; every reported number rechecked against the result files by `results/m5/check_numbers.py` |
| Manas Rastogi | M5 | Claude Code (Anthropic), Codex (OpenAI), Antigravity (Gemini) | Build a real-time two-lane live camera on the M5 path with model-file integrity checks, measure the M5 app on a physical phone, build the initial source-based RAG chat, and update my M5 report and Week 6 log rows | Added two native ONNX Runtime lanes (`LiveModels.kt`), multi-box tracking (`live_session.dart`, `detections.dart`), SHA-256 model verification (`bundle.dart`, `pipeline.json`), phone benchmark and golden runs on the Samsung Galaxy S23 FE (PR #37), M5 report and Week 6 log updates (PR #40), and the initial source-based RAG chat client and server API (`feature/chat`, `fd60e37`) | `flutter analyze` clean; `flutter test` passed (120 passed, 3 skipped); S23 FE profile timing (2,470 ms with mirror / 2,193 ms without at 1600 x 2133, 631 MB VmHWM, 113.0 MB arm64 APK), live-lane parity (max abs diff <= 9e-6 vs `flutter_onnxruntime`), 15/15 `golden_photos_test.dart` snake calls, verdicts, top-3 species and crops matched the Python reference (probability diff <= 0.0105 on fp16 ARM); code review findings fixed before merge |
| Jayesh Bansal | M6 | Antigravity (Gemini) | Fix AniDex picking random species for unknown/non-classified inputs (e.g. humans), make the live camera full-screen 9:16 with aligned snake boxes, and create a user guide | Added raw cosine similarity gating (`minCosine = 0.66`) alongside softmax confidence in AniDex and a dedicated "Not in AniDex" card for unknown inputs; replaced the landscape preview wrapper in `live_review_screen.dart` with a full-screen 9:16 `Stack` + `OverflowBox` keeping `SnakeBoxesOverlay` aligned inside `CameraPreview.child`; wrote `documentation/user-guide.md` (PR #49) | `flutter analyze` clean and 36/36 targeted tests passed after merging `main`, including a new out-of-catalog AniDex unit test; live camera 9:16 visual alignment pending check on a physical device |
| Vikas | M6 | Codex (OpenAI) | Find the cause of distant rescuer results, review the PR feedback, add official Farrukhabad referrals, and document the two-phone alert check with screenshots | Default the directory to a 25 km radius even when location was already available; add Farrukhabad DFO office and UP Forest Department helpline entries without invented map pins; add sanitized phone-test screenshots and report limitations | Flutter analysis and focused contact/SOS tests; screenshots manually supplied by Vikas; one-hop delivery under 10 s is user-reported, not an instrumented latency measurement; third-hop relay and expert availability remain unverified |
| Puneet Bajaj | M6 | Claude Code (Anthropic) | Refit the safety thresholds behind the snake check, add the "Unknown" answer, measure the video path, retrain the snake check and detector, test on indiansnakes.org, deploy the web demo, draft the final report, developer guide and non-technical report | Code, Kaggle runs and report text in PRs #45, #46, #47 and the final M6 PR; failed retrains kept as negative results | Pass marks fixed before each run; scoring scripts reproduce earlier numbers; test split not used for tuning; I read and checked each document against the result files |
| Manas Rastogi | M6 | Claude Code (Anthropic), Codex (OpenAI), Antigravity (Gemini) | Run the RAG chat fully offline on the phone linked to camera captures with streaming, Markdown rendering and a Safety check switch; move photo preprocessing to native C via FFI with an optional online check; fix bottom tab label wrapping; measure chat on phone and update M6 documents | Ported RAG retrieval and guardrails with a bundled 2.17 MB knowledge pack and on-device Gemma 4 E2B streaming, warm-up, Markdown rendering and Safety check setting (`app/lib/chat/`); added C/NDK pixel preprocessing (`sg_pixels.c`) with Dart fallback and optional Hugging Face Space check (`online_check.dart`); fixed bottom tab labels; added `phone_chat_timing.py`; updated the M6 report, user guide, developer guide, non-technical report and Week 7 log (PR #55) | `flutter analyze` clean; `flutter test` passed (270 passed, 3 skipped on PR #55, including 11/11 Dart-vs-Python golden chat sections and `nav_labels_test.dart`); `pytest` passed (33 RAG/chat tests); `native_exact_test.dart` passed with 0 mismatches on the emulator; 138.2 MB arm64 split APK tested on S23 FE (cold/warm streaming latency, 10.8 s warm-up, Markdown); 16-question Gemma 4 E2B laptop evaluation; read-only review caught 8 streaming/lifecycle bugs fixed in `f9f678e` |

Earlier milestones' AI use is recorded in the M4 report, Appendix B.

## Appendix B: Terms

| Term | Meaning |
|---|---|
| A3 | The M4 classifier: MobileViT-S with an ArcFace head, trained on crops to the U-Net mask's box, scenery swapped half the time |
| M5_KD | A3 fine-tuned on the app's crops with distillation from B1; its epoch 1 is the frozen and shipped classifier |
| B1 | Bolon et al. (2022), the published ViT-L; it knows 62 of our 184 species |
| `distil_oi` | The snake check: EfficientNet-B0, three classes, feature distillation from BioCLIP, Open Images negatives |
| `distil_oi_v3` | The M6 retrain of the snake check with seven new kinds of non-snake (not kept, section 6.8) |
| M4 gate | The M4 detector and U-Net rule that says "no snake" when the box or mask is too weak; replaced by the snake check in the app |
| DR0 | The decision rules that turn the classifier's outputs into a verdict |
| theta_d, theta_who, theta_conf, tau_unknown | DR0's thresholds: WHO-listed probability mass; WHO head; top-species confidence; best cosine to a prototype |
| Prior, tau | Adding tau x log(training count) to each species' logit; tau 0.5 |
| Flip, mirror pass | Running the classifier on the crop and its mirror image and averaging |
| Halves pass | Rerunning the detector on the two halves of a photo to find a second snake (PR #44) |
| Calibration photos | 7,999 training-split photos from photographers outside training, used only to fit thresholds and cuts |
| Unknown pool | 97 species never trained on; 451 photos of 49 of them are scored |
| WHO-listed | On the WHO South-East Asia 2016 list of medically important snakes for India: Category 1 or 2 |
| WHO recall; lower bound | Share of WHO-listed snakes called dangerous; its 5th percentile over 1,000 photographer resamples |
| False alarm | A snake neither WHO-listed nor a viper or elapid called dangerous |
| Swap gap | Top-1 as is minus top-1 with the snake pasted onto another species' scenery |
| Measurable species | At least 5 photos in the scored split (158 on validation, 165 on test) |
| G3 slice | Held-out photos uploaded from 2022, of B1's 62 species |
| FREEZE | `results/m5/test/FREEZE.md`, the record of every model, threshold and rule, written before test |
| Dev clips | Video clips used only for tuning: synthetic clips of validation photos and real development clips |

## Appendix C: The frozen M5 pipeline and what M6 changed

FREEZE.md was written at 20:35 IST on 24 November 2026 and approved the same day, before any test photo was opened.
After it, a crash could be fixed and rerun, but no model, threshold or rule could change (M5 report, section 2.5).

| Part | Frozen in M5 | In the app after M6 |
|---|---|---|
| Snake check | `distil_oi`, fp16, cut 0.20484977503483762 | same (the retrain was not kept) |
| Detector, U-Net | M4 YOLO26n and U-Net, crop to the mask's box | same |
| Classifier | M5_KD epoch 1, mirror pass, prior tau 0.5 | same |
| Decision thresholds | refit behind the M4 gate: theta_d 0.0920, WHO head off, tau_unknown 0.661 | refit behind the snake check at a 0.97 bound: theta_d 0.0347, theta_who 0.0906, tau_unknown 0.778 |
| Video gate | M4 gate | snake check, 3 snake frames in a row |
| Lock | window 0.5 s, margin 0.05, switch 3 s, theta_conf 0.354 | switch 2 s; the rest the same |
| Second snake | | halves pass |

The frozen pipeline was scored once on test (section 6.1). The app's column has not been scored on test.

## Appendix D: Where the files are

| What | Where |
|---|---|
| Milestone reports and decks | `documentation/milestone 1` to `milestone 6` |
| Dataset notebooks (M2), model notebooks (M3, M4) | `notebooks/` |
| Library code | `src/serpentguard/` |
| M3, M4, M5 results | `results/m3/`, `results/m4/`, `results/m5/` (start with `results/m5/README.md`) |
| M6 safety refit | `results/m6/safety/` |
| M6 thresholds | `results/m6/thresholds/m6_thresholds.json` |
| M6 unknown sweep | `results/m6/unknown/` |
| M6 video path, video rule, lock switch | `results/m6/video_gate/`, `results/m6/video_rule/`, `results/m6/lock_switch/` |
| M6 multi-snake checks | `results/m6/multi_snake/`; detector retrain in `results/m6/detector/` |
| Snake-check retrain | `results/m6/snake_check/` |
| indiansnakes.org test | `results/m6/indiansnakes/` |
| App | `app/`; M5 app notes in `documentation/milestone 5/app-m5.md`; M6 thresholds tool `app/tool/m6/set_thresholds.py` |
| Web demo | `deploy/space/` |

## References

1. Bolon I. et al. (2022). [An artificial intelligence model to identify snakes from across the world](https://journals.plos.org/plosntds/article?id=10.1371/journal.pntd.0010647). *PLOS Neglected Tropical Diseases* 16(8): e0010647.
2. Stevens S. et al. (2024). [BioCLIP: a vision foundation model for the tree of life](https://arxiv.org/abs/2311.18803). CVPR.
3. Tan M., Le Q. (2019). [EfficientNet: rethinking model scaling for convolutional neural networks](https://arxiv.org/abs/1905.11946). ICML.
4. Hinton G., Vinyals O., Dean J. (2015). [Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531). NeurIPS Deep Learning Workshop.
5. Mehta S., Rastegari M. (2022). [MobileViT](https://arxiv.org/abs/2110.02178). ICLR.
6. Deng J. et al. (2019). [ArcFace: additive angular margin loss for deep face recognition](https://arxiv.org/abs/1801.07698). CVPR.
7. Indian Snakebite Initiative. [Indian Snakes](https://www.indiansnakes.org/), species pages, accessed 28 November 2026.
8. World Health Organization, Regional Office for South-East Asia (2016). [Guidelines for the Management of Snakebites, 2nd edition](https://cdn.who.int/media/docs/default-source/searo/india/health-topic-pdf/who-guidance-on-management-of-snakebites.pdf). Cited by page; the text is not reproduced here.
9. Selvaraju R. R. et al. (2017). [Grad-CAM: visual explanations from deep networks via gradient-based localization](https://arxiv.org/abs/1610.02391). ICCV.

<div style="page-break-before: always"></div>

# Team review and acknowledgment

Each team member signs one row after the review. By signing, each member confirms that they have reviewed this
document, understand its contents and agree with the submission.

| Team member name | Roll Number | Signature / acknowledgment | Date |
|---|---|---|---|
| Jayesh Bansal | 24f100185 | ![Jayesh Bansal](https://drive.google.com/uc?export=download&id=1imepTm_t9vgJVL367tWU-LPYcLq9Zet0) | 11 Dec 2026 |
| Vikas | 23f3001800 | Vikas | 12 Dec 2026 |
| Puneet Bajaj | 23f3002416 | Puneet Bajaj | 10 Dec 2026 |
| Manas Rastogi | 22f3001477 | ![Manas Rastogi](https://drive.google.com/uc?export=download&id=1j9vC0yjI-eb3lGfETUdnK3GAXq77__lT) | 13 Dec 2026 |
