"""Usage:  python main.py [--rows 8000] [--seed 42] [--n-iter 12]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write PNGs without a display
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import RocCurveDisplay

import data
import evaluation as ev
from models import build_models

OUT = Path(__file__).with_name("outputs")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def section(t: str) -> None:
    print(f"\n{'=' * 8} {t} {'=' * 8}")


def plot_comparison(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    t = table.sort_values("roc_auc")
    axes[0].barh(t.index, t["roc_auc"], color="#4c78a8")
    axes[0].set_xlim(t["roc_auc"].min() - 0.03, t["roc_auc"].max() + 0.01)
    axes[0].set_title("Test ROC-AUC (higher is better)")
    axes[0].set_xlabel("ROC-AUC")
    axes[1].barh(t.index, t["train_s"], color="#f58518")
    axes[1].set_title("Training time")
    axes[1].set_xlabel("seconds (this machine)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(probas: dict, y_test, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curves (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, model_name: str, path: Path) -> None:
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#54a24b")
    ax.set_title(f"What drives churn? Permutation importance - {model_name}")
    ax.set_xlabel("Drop in test ROC-AUC when the column is shuffled")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Churn model showdown with ensemble methods")
    ap.add_argument("--rows", type=int, default=8000, help="rows to generate (min 5000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-iter", type=int, default=12, help="random-search candidates per tuned model")
    args = ap.parse_args(argv)

    try:
        section("1. Data and fair setup")
        df = data.make_churn_data(args.rows, args.seed)
        data.validate(df)
        X_train, X_test, y_train, y_test = data.split(df, args.seed)
        assert list(X_train.columns) == list(X_test.columns) == data.FEATURES
        print(f"{len(df):,} customers, {len(data.NUMERIC)} numeric + {len(data.CATEGORICAL)} categorical features, "
              f"churn rate {df[data.TARGET].mean():.1%}")
        print(f"ONE stratified split (seed {args.seed}): train {len(X_train):,} / test {len(X_test):,}; "
              f"churn train {y_train.mean():.1%} test {y_test.mean():.1%}; identical features for every model")
        models, notes = build_models(args.seed)
        for n in notes:
            print("NOTE:", n)

        section("2. Model comparison (default settings, test set)")
        rows, probas, fitted = {}, {}, {}
        for name, model in models.items():
            metrics, proba = ev.evaluate(model, X_train, y_train, X_test, y_test)
            m, s = ev.cv_auc(models[name], X_train, y_train, args.seed)
            rows[name] = {**metrics, "cv_auc": m, "cv_auc_std": s}
            probas[name], fitted[name] = proba, model
        base = pd.DataFrame(rows).T.astype(float)
        print(base[["accuracy", "f1", "roc_auc", "precision", "recall", "train_s", "predict_s", "cv_auc", "cv_auc_std"]]
              .sort_values("roc_auc", ascending=False).round(4).to_string())

        section(f"3. Light hyperparameter tuning (RandomizedSearchCV, {args.n_iter} candidates, 3-fold CV on TRAIN only)")
        tuned_rows, tuned_models = {}, {}
        for name in models:
            search = ev.tune(name, models[name], X_train, y_train, args.seed, args.n_iter)
            best_idx = int(search.best_index_)
            m, s = search.cv_results_["mean_test_score"][best_idx], search.cv_results_["std_test_score"][best_idx]
            tuned = clone(models[name]).set_params(**search.best_params_)
            metrics, proba = ev.evaluate(tuned, X_train, y_train, X_test, y_test)
            before_cv = base.loc[name, "cv_auc"]
            tuned_rows[name] = {"AUC_before(test)": base.loc[name, "roc_auc"], "AUC_after(test)": metrics["roc_auc"],
                                "F1_before": base.loc[name, "f1"], "F1_after": metrics["f1"],
                                "CV_AUC_after": m, "train_s_after": metrics["train_s"]}
            tuned_models[name] = (tuned, metrics, proba, m, s)
            print(f"{name}: best params {{{', '.join(f'{k[5:]}={v}' for k, v in search.best_params_.items())}}}")
        tuned_table = pd.DataFrame(tuned_rows).T
        tuned_table["AUC_change"] = tuned_table["AUC_after(test)"] - tuned_table["AUC_before(test)"]
        print("\nBefore vs after tuning (test set):")
        print(tuned_table.round(4).to_string())

        section("4. Final model choice (picked by cross-validated AUC on TRAIN, not by test score)")
        cand = {}
        for name in models:
            cand[(name, "default")] = base.loc[name, "cv_auc"]
            cand[(name, "tuned")] = tuned_models[name][3]
        (best_name, best_kind), best_cv = max(cand.items(), key=lambda kv: kv[1])
        print("CV ROC-AUC of every candidate:")
        for (n, k), v in sorted(cand.items(), key=lambda kv: -kv[1]):
            print(f"  {n:<16} {k:<8} {v:.4f}")
        final = tuned_models[best_name][0] if best_kind == "tuned" else fitted[best_name]
        final_metrics = tuned_models[best_name][1] if best_kind == "tuned" else base.loc[best_name].to_dict()
        print(f"\nFINAL MODEL: {best_name} ({best_kind}); test accuracy {final_metrics['accuracy']:.3f}, "
              f"F1 {final_metrics['f1']:.3f}, ROC-AUC {final_metrics['roc_auc']:.3f}")

        section("5. Feature importance for the final model (permutation, test set)")
        imp = ev.top_importances(final, X_test, y_test, args.seed)
        print(imp.head(8).round(4).to_string(index=False))
        print("\nTop 3 drivers in plain language (from the data):")
        for i, f in enumerate(imp["feature"].head(3), 1):
            print(f" {i}. {f}: {ev.describe_driver(df, f)}")

        OUT.mkdir(exist_ok=True)
        pd.concat([base.add_prefix("default_"), tuned_table], axis=1).round(4).to_csv(OUT / "results.csv")
        plot_comparison(base, OUT / "model_comparison.png")
        plot_roc(probas, y_test, OUT / "roc_curves.png")
        plot_importance(imp, f"{best_name} ({best_kind})", OUT / "feature_importance.png")
        print("\nSaved outputs/results.csv, model_comparison.png, roc_curves.png, feature_importance.png")
    except (ValueError, AssertionError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
