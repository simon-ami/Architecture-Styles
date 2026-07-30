from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

CLASS_DISPLAY_NAMES = {
    "Gothic architecture": "Gotik",
    "Romanesque architecture": "Romanik",
    "Baroque architecture": "Barock",
    "Bauhaus architecture": "Bauhaus",
    "International style": "International",
}


def _project_relative_path(value: object, project_root: Path) -> str:
    path = Path(str(value))
    if not path.is_absolute():
        path = project_root / path
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def evaluate_predictions(
    metadata: pd.DataFrame,
    predictions: Sequence[str],
    classes: Sequence[str],
    *,
    scores: np.ndarray | None = None,
    score_label: str = "score",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    y_true = metadata["class"].to_numpy()
    y_pred = np.asarray(predictions)
    labels = list(classes)

    if len(y_pred) != len(metadata):
        raise ValueError(f"Expected {len(metadata)} predictions, received {len(y_pred)}.")
    unknown_predictions = sorted(set(y_pred) - set(labels))
    if unknown_predictions:
        raise ValueError(f"Predictions contain unknown classes: {unknown_predictions}")

    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    per_class = pd.DataFrame(
        {
            "class": labels,
            "precision": precision,
            "recall": recall,
            "f1": per_class_f1,
            "support": support.astype(int),
        }
    )
    metrics: dict[str, object] = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "images": int(len(metadata)),
        "classes": labels,
        "per_class": per_class.to_dict(orient="records"),
        "confusion_matrix": matrix.tolist(),
    }

    prediction_frame = metadata[
        ["image_id", "image_path", "class", "split", "duplicate_group_id"]
    ].rename(columns={"class": "true_class"})
    prediction_frame = prediction_frame.copy()
    prediction_frame["predicted_class"] = y_pred
    prediction_frame["correct"] = prediction_frame["true_class"].eq(
        prediction_frame["predicted_class"]
    )
    _append_scores(prediction_frame, scores, labels, score_label)
    return metrics, per_class, prediction_frame


def save_evaluation(
    output_dir: Path,
    metrics: dict[str, object],
    per_class: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    project_root: Path,
    figure_path: Path,
    title: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    per_class.to_csv(output_dir / "per_class_metrics.csv", index=False)
    stored_predictions = predictions.copy()
    stored_predictions["image_path"] = stored_predictions["image_path"].map(
        lambda value: _project_relative_path(value, project_root)
    )
    stored_predictions.to_csv(output_dir / "predictions.csv", index=False)
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        metrics["classes"],
        figure_path,
        title=title,
    )


def plot_confusion_matrix(
    matrix: np.ndarray,
    classes: Sequence[str],
    output_path: Path,
    *,
    title: str,
) -> None:
    display_classes = [CLASS_DISPLAY_NAMES.get(class_name, class_name) for class_name in classes]
    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    axis.set(
        title=title,
        xlabel="Vorhersage",
        ylabel="Tatsächliche Klasse",
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=display_classes,
        yticklabels=display_classes,
    )
    axis.title.set_fontsize(18)
    axis.xaxis.label.set_fontsize(14)
    axis.yaxis.label.set_fontsize(14)
    axis.tick_params(axis="both", labelsize=12)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold else "black",
                fontsize=15,
            )
    figure.tight_layout(pad=1.0)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _append_scores(
    predictions: pd.DataFrame,
    scores: np.ndarray | None,
    classes: list[str],
    score_label: str,
) -> None:
    if scores is None:
        return
    score_array = np.asarray(scores)
    if score_array.shape != (len(predictions), len(classes)):
        raise ValueError(
            "Decision score matrix must have shape "
            f"({len(predictions)}, {len(classes)}), got {score_array.shape}."
        )
    predictions[f"prediction_{score_label}"] = score_array.max(axis=1)
    for index, class_name in enumerate(classes):
        predictions[f"{score_label}_{_slug(class_name)}"] = score_array[:, index]


def _slug(value: str) -> str:
    return "_".join(value.lower().replace("/", " ").split())
