"""ROC and precision-recall curves for the venomous call, validation photos behind the snake check.

Positives are WHO Category 1-2 photos; negatives are harmless photos (outside the WHO list and the viper and elapid
families), the same two groups as the report's WHO recall and "harmless snakes called dangerous". Each curve sweeps one
danger signal the rules read; a photo the snake check drops scores below every cut, so it counts as a miss. The M6
and frozen M5 rules are marked as points: the rules OR several signals, so they sit off any single curve.
Validation only; no test photo is read.

Usage: python roc_pr.py --repo <SerpentGuard checkout> --m5-data <work-dirs/.../m5-results>
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

HERE = Path(__file__).resolve().parent
SNAKE_CUT = 0.20484977503483762
VARIANT = "flip + prior"
SIGNALS = {"WHO-listed species mass (theta_d)": "listed_mass", "WHO head (theta_who)": "who_listed"}
COLOURS = ("#1f6f8b", "#c8553d")
plt.rcParams.update({"font.size": 13})
FIGURE = HERE / "venomous_roc_pr.png"
SUMMARY = HERE / "venomous_roc_pr.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--m5-data", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    sys.path.insert(0, str(args.m5_data / "g3"))
    from serpentguard import decide
    import refit_new as rn

    run_dir = args.m5_data / "g3/out_kd/M5_KD"
    tables = decide.repo_tables()
    prototypes = np.load(run_dir / "prototypes.npz")["plain"]
    sets, _ = rn.variant_outputs(run_dir, VARIANT)
    val = sets["val"]
    scores = pd.read_csv(args.m5_data / "g4/runs/distil_oi/scores_kernel/scores_val.csv").set_index("path")
    snake = scores["p_snake"].reindex(val["paths"]).to_numpy(float) >= SNAKE_CUT

    m6 = decide.Thresholds(**json.loads((args.repo / "results/m6/thresholds/m6_thresholds.json").read_text())["thresholds"])
    frozen = decide.Thresholds(**json.loads((args.m5_data / "g3/refit_new.json").read_text())
                               [f"KD {VARIANT}"]["chosen"]["thresholds"])
    listed, outside = decide.listed_and_outside(val["labels"], tables)
    keep = listed | outside
    y = listed[keep]

    found = decide.signals(val, m6.temperature, m6.temperature_who, prototypes, tables)
    points = {}
    for name, thresholds in (("M6 rule", m6), ("Frozen M5 rule", frozen)):
        label = decide.decide(val, thresholds, prototypes, tables, snake, None).label[keep]
        dangerous = label == "dangerous"
        points[name] = {"false_alarm": float(dangerous[~y].mean()), "who_recall": float(dangerous[y].mean()),
                        "precision": float(y[dangerous].mean())}

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4))
    curves = {}
    for (title, field), colour in zip(SIGNALS.items(), COLOURS):
        score = np.where(snake, getattr(found, field), -1.0)[keep]
        fpr, tpr, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        curves[title] = {"roc_auc": float(auc(fpr, tpr)), "average_precision": float(average_precision_score(y, score))}
        left.plot(fpr, tpr, color=colour, label=f"{title}, AUC {curves[title]['roc_auc']:.3f}")
        right.plot(recall, precision, color=colour, label=f"{title}, AP {curves[title]['average_precision']:.3f}")
    for (name, p), marker in zip(points.items(), ("*", "o")):
        left.plot(p["false_alarm"], p["who_recall"], marker, color="black", markersize=11 if marker == "*" else 7,
                  label=f"{name}: recall {p['who_recall']:.3f}, false alarm {p['false_alarm']:.1%}")
        right.plot(p["who_recall"], p["precision"], marker, color="black", markersize=11 if marker == "*" else 7,
                   label=f"{name}: recall {p['who_recall']:.3f}, precision {p['precision']:.3f}")
    base = y.mean()
    left.plot([0, 1], [0, 1], ":", color="grey", label="Chance")
    right.axhline(base, ls=":", color="grey", label=f"Chance (share WHO-listed, {base:.3f})")
    left.set(xlabel="Harmless snakes called dangerous (false alarm rate)", ylabel="WHO Cat 1-2 recall",
             title="ROC: venomous call", xlim=(0, 1), ylim=(0, 1.01))
    right.set(xlabel="WHO Cat 1-2 recall", ylabel="Precision of a dangerous call",
              title="Precision-recall: venomous call", xlim=(0, 1), ylim=(0, 1.01))
    for ax in (left, right):
        ax.legend(fontsize=10.5, loc="lower right" if ax is left else "center left")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Validation behind the snake check: {int(y.sum()):,} WHO-listed and {int((~y).sum()):,} harmless photos",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)

    shuffled = np.random.default_rng(0).permutation(y)
    control = float(auc(*roc_curve(shuffled, np.where(snake, found.listed_mass, -1.0)[keep])[:2]))
    assert abs(control - 0.5) < 0.05, f"shuffled-label control AUC {control:.3f} is not near 0.5"
    summary = {"control_shuffled_labels_roc_auc": control, "positives_who_listed": int(y.sum()), "negatives_harmless": int((~y).sum()),
               "snake_check_kept_who_listed": float(snake[listed].mean()), "curves": curves, "points": points}
    SUMMARY.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
