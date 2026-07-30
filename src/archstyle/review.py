from __future__ import annotations

import html
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

REVIEW_COLUMNS = [
    "image_id",
    "image_path",
    "class",
    "keep",
    "reason_removed",
    "notes",
    "review_state",
    "reviewed_at",
    "review_required",
    "review_reasons",
    "candidate_split",
    "candidate_rank",
    "embedding_outlier_score",
    "exact_duplicate_group",
    "near_duplicate_group",
    "duplicate_conflict",
    "audit_flags",
]
REMOVAL_REASONS = (
    "interior",
    "drawing",
    "render",
    "context_free_detail",
    "duplicate",
    "ambiguous_style",
    "poor_quality",
    "watermarked",
    "text_label",
    "other",
    "unreadable",
)

REVIEW_REASON_INFO = {
    "evaluation_candidate": (
        "Evaluation candidate",
        "#1d4ed8",
        "Randomly selected for the curated validation/test set. Keep it only if the label and "
        "image "
        "quality are trustworthy; it does not need to be an unusually easy example.",
    ),
    "embedding_outlier": (
        "Embedding outlier",
        "#a21caf",
        "ResNet18 considers this visually unusual for its assigned class. Inspect for a wrong "
        "label, "
        "interior, rendering, unusual crop, or a valid but uncommon example.",
    ),
    "random_train_check": (
        "Random training check",
        "#047857",
        "Random spot-check used to estimate training-set noise. Apply the normal keep/remove "
        "rules.",
    ),
    "cross_class_duplicate": (
        "Cross-class duplicate conflict",
        "#b91c1c",
        "A near-duplicate appears in more than one class. Compare the group and retain only the "
        "defensible class assignment.",
    ),
    "audit_flag": (
        "Automatic audit flag",
        "#b45309",
        "The file triggered an automatic integrity or dimension check. Inspect the audit flags "
        "below.",
    ),
}


def local_file_url(path: Path) -> str:
    return path.resolve().as_uri()


def duplicate_decision_badge(member: pd.Series) -> str:
    if member["review_state"] not in {"reviewed", "auto_removed"}:
        return ""
    if member["keep"] == "1":
        return (
            ' <span style="background:#dcfce7;color:#166534;padding:2px 6px;'
            'border-radius:3px;font-weight:600">Kept</span>'
        )
    return (
        ' <span style="background:#fee2e2;color:#991b1b;padding:2px 6px;'
        'border-radius:3px;font-weight:600">Removed</span>'
    )


def read_csv_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def synchronize_review_file(audit: pd.DataFrame, review_path: Path) -> pd.DataFrame:
    previous = (
        read_csv_text(review_path) if review_path.exists() and review_path.stat().st_size else None
    )
    previous_by_id = (
        previous.set_index("image_id").to_dict("index")
        if previous is not None and "image_id" in previous.columns
        else {}
    )

    records: list[dict[str, str]] = []
    for audit_record in audit.to_dict("records"):
        image_id = audit_record["image_id"]
        old = previous_by_id.get(image_id, {})
        unreadable = audit_record["file_status"] != "readable"
        record = {
            "image_id": image_id,
            "image_path": audit_record["image_path"],
            "class": audit_record["class"],
            "keep": old.get("keep", "0" if unreadable else ""),
            "reason_removed": old.get("reason_removed", "unreadable" if unreadable else ""),
            "notes": old.get("notes", ""),
            "review_state": old.get("review_state", "auto_removed" if unreadable else "pending"),
            "reviewed_at": old.get("reviewed_at", ""),
            "review_required": old.get("review_required", ""),
            "review_reasons": old.get("review_reasons", ""),
            "candidate_split": old.get("candidate_split", "train"),
            "candidate_rank": old.get("candidate_rank", ""),
            "embedding_outlier_score": old.get("embedding_outlier_score", ""),
            "exact_duplicate_group": audit_record["exact_duplicate_group"],
            "near_duplicate_group": audit_record["near_duplicate_group"],
            "duplicate_conflict": str(
                str(audit_record["duplicate_conflict"]).strip().lower() in {"1", "true"}
            ).lower(),
            "audit_flags": audit_record["audit_flags"],
        }
        if unreadable:
            record.update(keep="0", reason_removed="unreadable", review_state="auto_removed")
        records.append(record)

    review = pd.DataFrame(records, columns=REVIEW_COLUMNS)
    _write_csv_atomic(review, review_path)
    return review


def record_decision(
    review_path: Path,
    image_id: str,
    *,
    keep: bool,
    reason_removed: str = "",
    notes: str = "",
) -> pd.DataFrame:
    review = read_csv_text(review_path)
    matches = review.index[review["image_id"].eq(image_id)].tolist()
    if len(matches) != 1:
        raise KeyError(f"Expected exactly one review row for image_id {image_id!r}.")
    if not keep and reason_removed not in REMOVAL_REASONS:
        raise ValueError(f"Unknown removal reason: {reason_removed!r}.")

    index = matches[0]
    review.loc[index, "keep"] = "1" if keep else "0"
    review.loc[index, "reason_removed"] = "" if keep else reason_removed
    review.loc[index, "notes"] = notes.strip()
    review.loc[index, "review_state"] = "reviewed"
    review.loc[index, "reviewed_at"] = datetime.now(UTC).isoformat()
    _write_csv_atomic(review, review_path)
    return review


def validate_review(review_path: Path, audit_path: Path) -> dict[str, object]:
    if not audit_path.exists():
        raise FileNotFoundError(f"Audit file does not exist: {audit_path}")
    if not review_path.exists():
        raise FileNotFoundError(f"Review file does not exist: {review_path}")

    audit = read_csv_text(audit_path)
    review = read_csv_text(review_path)
    if audit.empty:
        raise ValueError("Audit contains no images. Add the dataset and run the audit first.")
    if review["image_id"].duplicated().any():
        raise ValueError("Review file contains duplicate image_id values.")
    if set(review["image_id"]) != set(audit["image_id"]):
        raise ValueError("Review file does not match the current audit. Re-run the audit first.")

    if not review["review_required"].isin(["0", "1"]).all():
        raise ValueError("Review plan is missing. Run `make prepare-review` first.")
    required = review[review["review_required"].eq("1")]
    pending = required[~required["review_state"].isin(["reviewed", "auto_removed"])]
    if not pending.empty:
        raise ValueError(f"Selective review is incomplete: {len(pending)} required images pending.")

    invalid_keep = review[~review["keep"].isin(["0", "1"])]
    if not invalid_keep.empty:
        raise ValueError(f"Review file has {len(invalid_keep)} rows without a valid keep decision.")
    removed = review[review["keep"].eq("0")]
    invalid_reasons = removed[~removed["reason_removed"].isin(REMOVAL_REASONS)]
    if not invalid_reasons.empty:
        raise ValueError(f"Review file has {len(invalid_reasons)} invalid removal reasons.")
    kept_with_reason = review[review["keep"].eq("1") & review["reason_removed"].ne("")]
    if not kept_with_reason.empty:
        raise ValueError("Kept images must not have a removal reason.")

    accepted = review[review["keep"].eq("1")]
    return {
        "total": int(len(review)),
        "accepted": int(len(accepted)),
        "removed": int(len(removed)),
        "required": int(review["review_required"].eq("1").sum()),
        "manually_reviewed": int(review["review_state"].eq("reviewed").sum()),
        "weakly_accepted": int(review["review_state"].eq("weakly_accepted").sum()),
        "accepted_by_class": accepted.groupby("class").size().to_dict(),
        "removed_by_reason": removed.groupby("reason_removed").size().to_dict(),
    }


def launch_review_app(config_path: str | Path = "configs/dataset.yaml"):
    from archstyle.config import load_dataset_config

    config = load_dataset_config(config_path)
    return ReviewApp(config.project_root, config.audit_path, config.review_path).display()


class ReviewApp:
    def __init__(self, project_root: Path, audit_path: Path, review_path: Path) -> None:
        import ipywidgets as widgets

        self.widgets = widgets
        self.project_root = project_root
        self.audit = read_csv_text(audit_path)
        self.review_path = review_path
        self.review = read_csv_text(review_path)
        self.position = 0

        classes = ["All classes", *sorted(self.review["class"].unique())]
        self.class_filter = widgets.Dropdown(options=classes, description="Class")
        self.state_filter = widgets.Dropdown(
            options=["Required pending", "Required all", "Reviewed", "All"],
            value="Required pending",
            description="Queue",
        )
        self.reason_filter = widgets.Dropdown(
            options=[
                ("All flags", "all"),
                *[(info[0], reason) for reason, info in REVIEW_REASON_INFO.items()],
            ],
            description="Flag",
        )
        self.reason = widgets.Dropdown(
            options=[("Select reason...", ""), *[(reason, reason) for reason in REMOVAL_REASONS]],
            description="Remove as",
            layout=widgets.Layout(width="320px"),
        )
        self.notes = widgets.Text(description="Notes", layout=widgets.Layout(width="100%"))
        self.image = widgets.Image(layout=widgets.Layout(max_width="900px", max_height="500px"))
        self.review_context = widgets.HTML()
        self.technical_details = widgets.HTML()
        self.technical = widgets.Accordion(children=[self.technical_details])
        self.technical.set_title(0, "Technical details")
        self.technical.selected_index = None
        self.duplicates = widgets.HTML()
        self.progress = widgets.HTML()
        self.message = widgets.HTML()
        self.keep_button = widgets.Button(description="Keep", button_style="success", icon="check")
        self.remove_button = widgets.Button(
            description="Remove", button_style="danger", icon="times"
        )
        self.previous_button = widgets.Button(description="Previous", icon="arrow-left")
        self.next_button = widgets.Button(description="Next", icon="arrow-right")

        self.class_filter.observe(self._on_filter_change, names="value")
        self.state_filter.observe(self._on_filter_change, names="value")
        self.reason_filter.observe(self._on_filter_change, names="value")
        self.keep_button.on_click(self._keep)
        self.remove_button.on_click(self._remove)
        self.previous_button.on_click(self._previous)
        self.next_button.on_click(self._next)

    def display(self):
        from IPython.display import display

        controls = self.widgets.HBox([self.class_filter, self.state_filter, self.reason_filter])
        decision = self.widgets.HBox(
            [self.reason, self.notes], layout=self.widgets.Layout(width="100%")
        )
        actions = self.widgets.HBox(
            [self.previous_button, self.keep_button, self.remove_button, self.next_button]
        )
        panel = self.widgets.VBox(
            [
                controls,
                self.progress,
                self.review_context,
                self.image,
                self.duplicates,
                decision,
                actions,
                self.technical,
                self.message,
            ]
        )
        self._render()
        display(panel)
        return panel

    def _filtered(self) -> pd.DataFrame:
        review = self.review
        if self.class_filter.value != "All classes":
            review = review[review["class"].eq(self.class_filter.value)]
        state = self.state_filter.value
        if state == "Required pending":
            review = review[
                review["review_required"].eq("1") & review["review_state"].eq("pending")
            ]
        elif state == "Required all":
            review = review[review["review_required"].eq("1")]
        elif state == "Reviewed":
            review = review[review["review_state"].isin(["reviewed", "auto_removed"])]
        if self.reason_filter.value != "all":
            reason = self.reason_filter.value
            review = review[
                review["review_reasons"].str.split(";").map(lambda values: reason in values)
            ]
        return review.reset_index(drop=True)

    def _render(self) -> None:
        filtered = self._filtered()
        if filtered.empty:
            self.image.value = b""
            self.review_context.value = ""
            self.technical_details.value = ""
            self.duplicates.value = ""
            self.progress.value = self._progress_text()
            return
        self.position = min(self.position, len(filtered) - 1)
        row = filtered.iloc[self.position]
        image_path = self.project_root / row["image_path"]
        self.image.value = image_path.read_bytes()
        suffix = image_path.suffix.lower().lstrip(".")
        self.image.format = "jpeg" if suffix == "jpg" else suffix
        self.notes.value = row["notes"]
        if row["reason_removed"] in REMOVAL_REASONS:
            self.reason.value = row["reason_removed"]
        audit_row = self.audit[self.audit["image_id"].eq(row["image_id"])].iloc[0]
        self.review_context.value = _review_context_html(row)
        rank = f" #{html.escape(row['candidate_rank'])}" if row["candidate_rank"] else ""
        score = _format_score(row["embedding_outlier_score"])
        score_text = f"<br>Embedding distance: {score}" if score else ""
        self.technical_details.value = (
            f"<b>Path:</b> {html.escape(row['image_path'])}<br>"
            f"<b>Dimensions:</b> {audit_row['width']} x {audit_row['height']}<br>"
            f"<b>Audit flags:</b> {html.escape(audit_row['audit_flags'] or 'none')}<br>"
            f"<b>Candidate:</b> {html.escape(row['candidate_split'])}{rank}"
            f"{score_text}"
        )
        self.duplicates.value = self._duplicate_text(row)
        self.progress.value = self._progress_text(self.position + 1, len(filtered))
        self.message.value = ""

    def _duplicate_text(self, row: pd.Series) -> str:
        group_id = row["near_duplicate_group"]
        if not group_id:
            return ""
        members = self.review[self.review["near_duplicate_group"].eq(group_id)]
        lines = []
        for _, member in members.iterrows():
            image_path = member["image_path"]
            url = local_file_url(self.project_root / image_path)
            decision = duplicate_decision_badge(member)
            lines.append(
                f"{html.escape(member['class'])}: "
                f'<a href="{html.escape(url, quote=True)}" title="Open image">'
                f"{html.escape(image_path)}</a>{decision}"
            )
        conflict = " <b>(cross-class conflict)</b>" if row["duplicate_conflict"] == "true" else ""
        return f"<b>Duplicate group:</b> {html.escape(group_id)}{conflict}<br>" + "<br>".join(lines)

    def _progress_text(self, current: int | None = None, total: int | None = None) -> str:
        required = self.review[self.review["review_required"].eq("1")]
        pending = int(required["review_state"].eq("pending").sum())
        reviewed = len(required) - pending
        subset = f" | filtered {current}/{total}" if current is not None else ""
        return f"<b>Required review:</b> {reviewed}/{len(required)}, {pending} pending{subset}"

    def _save(self, keep: bool, reason: str = "") -> None:
        filtered = self._filtered()
        if filtered.empty:
            return
        image_id = filtered.iloc[self.position]["image_id"]
        try:
            self.review = record_decision(
                self.review_path,
                image_id,
                keep=keep,
                reason_removed=reason,
                notes=self.notes.value,
            )
        except ValueError as error:
            self.message.value = f"<span style='color:#b91c1c'>{html.escape(str(error))}</span>"
            return
        self._render()

    def _keep(self, _button) -> None:
        self._save(keep=True)

    def _remove(self, _button) -> None:
        self._save(keep=False, reason=self.reason.value)

    def _previous(self, _button) -> None:
        self.position = max(0, self.position - 1)
        self._render()

    def _next(self, _button) -> None:
        self.position += 1
        self._render()

    def _on_filter_change(self, _change) -> None:
        self.position = 0
        self._render()


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _review_context_html(row: pd.Series) -> str:
    reasons = list(filter(None, row["review_reasons"].split(";")))
    class_name = html.escape(row["class"])
    if not reasons:
        return f"<div style='font-size:18px;font-weight:700'>{class_name}</div>"

    badges = []
    explanations = []
    for reason in reasons:
        label, color, explanation = REVIEW_REASON_INFO.get(
            reason, (reason.replace("_", " ").title(), "#4b5563", "Review this flagged image.")
        )
        badges.append(
            f"<span style='display:inline-block;background:{color};color:white;padding:3px 7px;"
            f"margin-left:6px;border-radius:4px;font-size:12px;font-weight:700'>"
            f"{html.escape(label)}</span>"
        )
        explanations.append(html.escape(explanation))
    return (
        "<div style='padding:8px 10px;border-left:4px solid #374151;background:#f9fafb'>"
        f"<div style='font-size:18px;font-weight:700'>{class_name}{''.join(badges)}</div>"
        f"<div style='margin-top:4px'>{' '.join(explanations)}</div></div>"
    )


def _format_score(value: str) -> str:
    if not value:
        return ""
    try:
        return f"{float(value):.3f}"
    except ValueError:
        return html.escape(value)
