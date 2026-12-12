# The frozen M5 app pipeline on indiansnakes.org

We asked how the frozen M5 pipeline does on photos from a source it never trained on: the species pages of **indiansnakes.org**, the website of the Indian Snakebite Initiative (https://www.indiansnakes.org/). We ran it on 28 November 2026, after the M5 review, on a laptop CPU, with no paid API.

**What we found.** Top-1 species accuracy is 57.5%, close to the 60.4% on the locked test's Indian photos, and 98.2% of WHO-listed photos were called dangerous (54 of 55). So the model is not much worse on photos from a different source, but naming an Indian species is still right only about 6 times in 10.

**What we did.** The site's own "Snake Search" lists 266 species, and 160 of them are among the 184 classes the model knows. From each of those 160 species pages we took up to 4 photos, browsing the public pages as a visitor would. That gave 479 photos; 1 could not be decoded, so 478 were scored. The site's species is the label. Every photo went through `app/tool/m5/reference_m5.py`, the Python reference the app's Dart code is tested against. It runs the exposure fix, the snake check, the detector and U-Net crop, M5_KD with mirror pass and prior, and the decision rules with the app's thresholds.

## Results (478 photos, 160 species; 95% intervals from 1,000 resamples of whole species)

| Measure | indiansnakes.org | Locked test (for comparison) |
|---|---:|---:|
| Snake check says "snake" | 99.6% | 99.3% |
| Top-1 species | **57.5%** (51.5 to 64.0%) | 60.4% on the test's Indian photos |
| Top-3 species | **78.7%** (73.9 to 83.6%) | — |
| WHO-listed photos called dangerous | **98.2%**, 54 of 55 (93 to 100%) | 94.4% |
| Harmless photos called dangerous (not a viper, elapid or *Rhabdophis*) | 14.8% of 338 (10.8 to 19.2%) | 21.6% |
| Species with every photo named right / none right | 58 / 44 of 160 | |

- The "Big Four" (spectacled cobra, Russell's viper, common krait, saw-scaled viper) and the king cobra: 18 of 20 photos were named right and **all 20 were called dangerous**. The two misnamed photos got a lookalike: a monocled cobra for a spectacled cobra, and a Travancore wolf snake (a harmless krait mimic) for a common krait. Both still came out "dangerous". For the 51 pit viper photos, 32 were named right and all 51 were called dangerous.
- The one WHO-listed photo we missed is a Levantine viper (*Macrovipera lebetinus*), answered "could be dangerous".
- Top-1 (57.5%) is close to the test's Indian photos (60.4%). The model is not much worse on photos from a different source, but species naming on Indian snakes is still only about 6 in 10.

## Leakage check

The site's photographers may also post on iNaturalist, so we compared each site photo's perceptual hash with all 121,566 dataset photos. The hash is the dataset's own (32 x 32 grey, DCT, 8 x 8 against the median, `leakage.py`). **None is within 4 bits** (M2's near-copy rule). The closest is 6 bits away, and the ten closest are all of other species, so they are chance collisions. As an instrument check, the same function rehashes 20 random validation photos to exactly their stored hashes. A perceptual hash could still miss copies that were cropped or re-watermarked.

## Files

`photos.json` (species index in `data/classes.csv` -> photo files on https://api.indiansnakes.org/u/), `score_site.py`, `site_predictions.csv` (one row per photo), `site_summary.json`, `site_stats.json`, `leakage.py`, `leakage.json`, `figure_examples.py`. The photos and the example figure are not in this repo. They belong to their photographers (each carries the photographer's watermark), so they stay in the team's private copy and the presentation, credited.

**Source:** Indian Snakebite Initiative, *Indian Snakes*, https://www.indiansnakes.org/ (species pages, accessed
28 November 2026). Photos © the photographers named on each photo.
