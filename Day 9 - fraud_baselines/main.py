from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score, recall_score
from sklearn.preprocessing import StandardScaler

import data
from modeling import CONFIGS, run_experiments
from regression_part import interpret, run_regression
from selection import VoteSelector

OUT = Path(__file__).with_name("outputs")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def plot_confusions(preds, y_test, path: Path) -> None:
    fig, axes = plt.subplots(2, 6, figsize=(25, 8))
    for ax, ((kind, cfg), pred) in zip(axes.ravel(), sorted(preds.items(), key=lambda kv: (kv[0][0] != "Logistic Regression", kv[0][1]))):
        ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False,
                                                display_labels=["legit", "fraud"], cmap="Blues")
        ax.set_title(f"{kind}\n{cfg}", fontsize=9)
    fig.suptitle("Confusion matrices on the untouched test set (rows = actual, columns = predicted)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pr(scores, y_test, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, kind in zip(axes, ("Logistic Regression", "Decision Tree")):
        for (k, cfg), sc in scores.items():
            if k == kind and cfg[0] not in "EF":   # E reuses B's scores
                PrecisionRecallDisplay.from_predictions(y_test, sc, ax=ax, name=cfg)
        ax.axhline(y_test.mean(), ls="--", color="grey", lw=1)
        ax.set_title(f"{kind}: precision-recall (dashed = random guessing)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fraud detection baselines on imbalanced data")
    ap.add_argument("--rows", type=int, default=20_000, help="dataset size (min 5000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fn-cost", type=float, default=100.0, help="cost of one missed fraud (illustrative)")
    ap.add_argument("--fp-cost", type=float, default=5.0, help="cost of one false alarm (illustrative)")
    args = ap.parse_args(argv)

    try:
        section("1. Data and class imbalance")
        X, y = data.make_fraud_data(args.rows, args.seed)
        X_train, X_test, y_train, y_test = data.split(X, y, args.seed)
        print(f"{len(X):,} rows, 20 features, fraud rate {y.mean():.2%} ({int(y.sum())} frauds)")
        print(f"train: {len(X_train):,} rows, {int(y_train.sum())} frauds ({y_train.mean():.2%}) | "
              f"test: {len(X_test):,} rows, {int(y_test.sum())} frauds ({y_test.mean():.2%})")
        assert abs(y_train.mean() - y_test.mean()) < 0.005, "split is not stratified"

        section("2. Why accuracy is misleading")
        dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        d_pred = dummy.predict(X_test)
        print(f"Model that NEVER flags fraud: accuracy = {accuracy_score(y_test, d_pred):.2%}, "
              f"fraud recall = {recall_score(y_test, d_pred, zero_division=0):.0%}  -> 'great' accuracy, zero use")

        section("3. Feature selection (fitted on TRAIN only; 3 techniques, keep features with >= 2 votes)")
        scaled = StandardScaler().set_output(transform="pandas").fit_transform(X_train)
        sel = VoteSelector(random_state=args.seed).fit(scaled, y_train)
        print(sel.votes_.assign(mi_score=sel.mi_scores_.round(4)).sort_values(["n_votes", "mi_score"], ascending=False)
              .to_string())
        chosen = sel.selected_features_
        info = [c for c in chosen if int(c[1:]) <= 6]
        redundant = [c for c in chosen if 7 <= int(c[1:]) <= 10]
        noise = [c for c in chosen if int(c[1:]) > 10]
        print(f"\nSelected {len(chosen)} of 20: {chosen}")
        print("By construction v01-v06 are informative, v07-v10 are linear mixes of them, v11-v20 are pure noise.")
        print(f"Selected: {len(info)}/6 informative, {len(redundant)}/4 redundant mixes, {len(noise)}/10 noise")

        section("4. SMOTE (training split only)")
        Xs = StandardScaler().set_output(transform="pandas").fit_transform(X_train)[chosen]
        Xr, yr = SMOTE(k_neighbors=5, random_state=args.seed).fit_resample(Xs, y_train)
        print(f"train before SMOTE: legit={int((y_train == 0).sum())}, fraud={int((y_train == 1).sum())}")
        print(f"train after  SMOTE: legit={int((yr == 0).sum())}, fraud={int((yr == 1).sum())} "
              f"(+{len(yr) - len(y_train)} synthetic frauds)")
        print(f"test set (never resampled): legit={int((y_test == 0).sum())}, fraud={int((y_test == 1).sum())}")
        assert (yr == 0).sum() == (yr == 1).sum() and len(yr) > len(y_train)

        section("5. Results on the test set (fraud = positive class)")
        results, preds, scores = run_experiments(X_train, X_test, y_train, y_test, args.seed,
                                                 fn_cost=args.fn_cost, fp_cost=args.fp_cost)
        show = results[["model", "setup", "accuracy", "precision", "recall", "f1", "pr_auc", "threshold", "cv_f1_mean", "cv_f1_std"]]
        print(show.round(3).to_string(index=False, na_rep="-"))
        print("\nConfusion matrix counts (test set):")
        print(results[["model", "setup", "TN", "FP", "FN", "TP"]].to_string(index=False))
        print(f"\nExpected cost on the test set (missed fraud = {args.fn_cost:g}, false alarm = {args.fp_cost:g}; "
              f"illustrative, change with --fn-cost/--fp-cost):")
        cost = results[["model", "setup", "FN", "FP", "cost"]].sort_values("cost")
        print(cost.to_string(index=False))
        best = cost.iloc[0]
        print(f"-> lowest cost: {best['model']} / {best['setup']}")

        OUT.mkdir(exist_ok=True)
        results.round(4).to_csv(OUT / "results.csv", index=False)
        plot_confusions(preds, y_test, OUT / "confusion_matrices.png")
        plot_pr(scores, y_test, OUT / "pr_curves.png")
        print("\nSaved outputs/results.csv, outputs/confusion_matrices.png, outputs/pr_curves.png")

        section("6. Regression part: LinearRegression on a generated numeric target")
        coef, m = run_regression(seed=args.seed)
        print(coef.to_string(index=False))
        print(f"\nintercept={m['intercept']:.2f}  R2 train={m['R2_train']:.3f}  R2 test={m['R2_test']:.3f}  "
              f"RMSE={m['RMSE_test']:.2f}  MAE={m['MAE_test']:.2f}  residual mean={m['residual_mean']:.2f} (std {m['residual_std']:.2f})")
        print("\nInterpretation:")
        for line in interpret(coef):
            print(" -", line)
    except (ValueError, AssertionError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
