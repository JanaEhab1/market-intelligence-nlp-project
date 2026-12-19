"""One way to compute, save and plot metrics, so every model is reported the same.

Usage:
    from mi.common.evaluation import evaluate
    evaluate(y_true, y_pred, labels=SENTIMENT_LABELS, module="sentiment", model="bilstm")
-> results/metrics_sentiment_bilstm.json and reports/figures/cm_sentiment_bilstm.png
"""
import json

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from mi.common.config import path


def evaluate(y_true, y_pred, labels: list[str], module: str, model: str, plot: bool = True) -> dict:
    metrics = {
        "module": module,
        "model": model,
        "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    out = path("results_dir")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"metrics_{module}_{model}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if plot:
        plot_confusion(metrics)
    return metrics


def plot_confusion(metrics: dict) -> None:
    """Draw the confusion matrix of a metrics dict -> reports/figures/cm_<module>_<model>.png"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    figs = path("figures_dir")
    figs.mkdir(parents=True, exist_ok=True)
    labels = metrics["labels"]
    # Newer scikit-learn needs an array here, not a list.
    disp = ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]), display_labels=labels)
    disp.plot(cmap="Blues", values_format="d")
    if len(labels) > 3:  # many labels overlap when written horizontally
        plt.xticks(rotation=40, ha="right", rotation_mode="anchor")
    plt.title(f"{metrics['module']} / {metrics['model']}  acc={metrics['accuracy']:.3f}")
    plt.tight_layout()
    plt.savefig(figs / f"cm_{metrics['module']}_{metrics['model']}.png", dpi=150)
    plt.close()
