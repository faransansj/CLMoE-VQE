"""Paper-specific continual-learning metrics without score rescaling.

Matrices are insertion-ordered mappings ``stage -> task -> score``. Stage
keys must exactly match ``tasks`` in order; each row contains exactly the
seen tasks (the lower triangle, including the diagonal). Scores must be
finite real numbers, not booleans. Missing and unexpected cells are errors.
Percentages remain percentages; caption scores above 100 are not normalized.

For a single task, forgetting and backward transfer are defined here as zero
(no previous tasks), extending the papers' otherwise undefined denominators.
"""

from collections.abc import Hashable, Iterable, Mapping, Sequence
import math
from numbers import Real
import re


Matrix = Mapping[Hashable, Mapping[Hashable, Real]]


def _score(value: Real, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{context} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{context} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{context} must be a finite real number")
    return result


def _validate_matrix(matrix: Matrix, tasks: Sequence[Hashable]) -> list[Hashable]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise ValueError("tasks must be an ordered sequence")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("tasks must not be empty")
    try:
        unique = set(tasks)
    except TypeError as exc:
        raise ValueError("task identifiers must be hashable") from exc
    if len(unique) != len(tasks):
        raise ValueError("task identifiers must be unique")
    if not isinstance(matrix, Mapping) or list(matrix) != tasks:
        raise ValueError("matrix stage order must exactly match tasks")
    for index, stage in enumerate(tasks):
        row = matrix[stage]
        if not isinstance(row, Mapping) or set(row) != set(tasks[:index + 1]):
            raise ValueError(f"incomplete or unexpected matrix row: {stage!r}")
        for task, value in row.items():
            _score(value, f"matrix[{stage!r}][{task!r}]")
    return tasks


def ap_forget_bwt_max(matrix: Matrix, tasks: Sequence[Hashable]) -> dict[str, float]:
    """Return ``AP``, ``Forget``, ``BWT`` for protocol A.

    Matches ``scripts/yonsei_dc1/scot_protocol.py:134-147`` (all tasks):
    AP is the final row's task mean; Forget averages each old task's best
    score from its own stage through the penultimate stage minus its final
    score; BWT averages final minus diagonal over old tasks. The final stage
    is excluded from the maximum, so Forget can be negative; no clipping.
    """
    tasks = _validate_matrix(matrix, tasks)
    final = matrix[tasks[-1]]
    old_count = len(tasks) - 1
    return {
        "AP": sum(final[task] for task in tasks) / len(tasks),
        "Forget": sum(
            max(matrix[stage][task] for stage in tasks[index:-1]) - final[task]
            for index, task in enumerate(tasks[:-1])
        ) / old_count if old_count else 0.0,
        "BWT": sum(final[task] - matrix[task][task] for task in tasks[:-1])
        / old_count if old_count else 0.0,
    }


def ap_af_diag(matrix: Matrix, tasks: Sequence[Hashable]) -> dict[str, float]:
    """Return ``AP`` and ``AF`` for CL-MoE (2503.00413v1, p. 6, Sec. 5).

    AP is the final task-macro mean. AF is the mean of diagonal minus final
    scores over all but the last task, using performance immediately after
    learning each task, not the historical maximum. Negative AF is retained.
    """
    tasks = _validate_matrix(matrix, tasks)
    final = matrix[tasks[-1]]
    old_count = len(tasks) - 1
    return {
        "AP": sum(final[task] for task in tasks) / len(tasks),
        "AF": sum(matrix[task][task] - final[task] for task in tasks[:-1])
        / old_count if old_count else 0.0,
    }


def ap_map_bwt(matrix: Matrix, tasks: Sequence[Hashable]) -> dict[str, float]:
    """Return ``AP``, ``MAP``, ``BWT`` for SMoLoRA (2411.13949v2, p. 5).

    Eq. 10: AP is the final seen-task mean, and MAP is the equal-weight
    average of each stage's seen-task mean (not the mean of all cells).
    Eq. 11: BWT is final minus diagonal, averaged over old tasks only.
    Scores retain their original scale, including caption scores above 100.
    """
    tasks = _validate_matrix(matrix, tasks)
    stage_ap = [
        sum(matrix[stage][task] for task in tasks[:index + 1]) / (index + 1)
        for index, stage in enumerate(tasks)
    ]
    final = matrix[tasks[-1]]
    old_count = len(tasks) - 1
    return {
        "AP": stage_ap[-1],
        "MAP": sum(stage_ap) / len(stage_ap),
        "BWT": sum(final[task] - matrix[task][task] for task in tasks[:-1])
        / old_count if old_count else 0.0,
    }


def mif(rates: Iterable[Real] | Mapping[Hashable, Real]) -> float:
    """Return the task-macro instruction-following rate (SMoLoRA Eq. 12).

    Each input is one dataset's mean binary compliance rate, already computed
    by its native instruction predicate. Accepts an iterable of rates or a
    dataset-to-rate mapping. Datasets have equal weight regardless of sample
    count. No automatic conversion: percentage inputs give percentage MIF,
    fractional inputs give fractional MIF. Empty/nonfinite inputs are errors.
    """
    if isinstance(rates, Mapping):
        rates = rates.values()
    if isinstance(rates, (str, bytes)):
        raise ValueError("rates must contain per-dataset real numbers")
    try:
        values = list(rates)
    except TypeError as exc:
        raise ValueError("rates must be an iterable of per-dataset rates") from exc
    if not values:
        raise ValueError("rates must not be empty")
    values = [_score(value, f"rates[{index}]") for index, value in enumerate(values)]
    return sum(values) / len(values)


def sema_curves(stage_dicts: Sequence[Mapping]) -> dict[str, list[float] | float]:
    """Return official SEMA micro metrics and separate task-macro metrics.

    ``stage_dicts`` is a nonempty chronological sequence, one entry per task
    starting at task 0. Entries are official ``cnn_accy`` dictionaries with a
    ``grouped`` member, or the grouped dictionaries themselves. Grouped data
    must contain ``total`` and one inclusive class-range key per seen task
    (e.g. ``00-09``); optional ``old``/``new`` summaries are not task groups.
    Ranges must partition classes contiguously from zero, retain all previous
    boundaries, and add exactly one task at each stage. All grouped scores
    must be finite. No sample-count inference or rounding is performed.

    Returned keys:
      * ``micro_curve``: supplied ``total`` scores in stage order.
      * ``micro_final``: final total accuracy (paper A_N).
      * ``micro_average``: mean of micro_curve (paper average incremental
        accuracy, A-bar).
      * ``task_macro_curve``: equal-weight mean of task-range scores per stage.
      * ``task_macro_final``: final task-macro mean.
      * ``task_macro_average``: mean of task_macro_curve across stages.

    Source: SEMA (2403.18886v3), Sec. 4.2; official ``utils/toolkit.py``
    computes ``total`` as sample-micro accuracy, ``models/base.py`` assigns
    it to ``top1``, and ``trainer.py`` averages the resulting top1 curve.
    The task-macro outputs are supplementary, not replacements for that
    official micro aggregation, especially on imbalanced datasets.
    """
    if (
        isinstance(stage_dicts, (str, bytes))
        or not isinstance(stage_dicts, Sequence)
        or not stage_dicts
    ):
        raise ValueError("stage_dicts must be a nonempty chronological sequence")
    micro_curve = []
    task_macro_curve = []
    previous_ranges = []
    for index, stage in enumerate(stage_dicts):
        if not isinstance(stage, Mapping):
            raise ValueError(f"stage {index} must be a mapping")
        grouped = stage.get("grouped", stage)
        if not isinstance(grouped, Mapping) or "total" not in grouped:
            raise ValueError(f"stage {index} must contain grouped total accuracy")
        ranges = []
        for key, value in grouped.items():
            score = _score(value, f"stage {index} grouped[{key!r}]")
            if key in {"total", "old", "new"}:
                continue
            match = re.fullmatch(r"([0-9]+)-([0-9]+)", key) if isinstance(key, str) else None
            if match is None:
                raise ValueError(f"stage {index} has unexpected grouped key: {key!r}")
            start, end = map(int, match.groups())
            if end < start:
                raise ValueError(f"stage {index} has invalid class range: {key!r}")
            ranges.append((start, end, score))
        ranges.sort()
        boundaries = [(start, end) for start, end, _ in ranges]
        if len(ranges) != index + 1 or boundaries[:-1] != previous_ranges:
            raise ValueError(f"stage {index} must retain prior tasks and add one class range")
        next_start = 0
        for start, end, _ in ranges:
            if start != next_start:
                raise ValueError(f"stage {index} class ranges must partition classes from zero")
            next_start = end + 1
        previous_ranges = boundaries
        micro_curve.append(_score(grouped["total"], f"stage {index} total"))
        task_macro_curve.append(sum(score for _, _, score in ranges) / len(ranges))
    return {
        "micro_curve": micro_curve,
        "micro_final": micro_curve[-1],
        "micro_average": sum(micro_curve) / len(micro_curve),
        "task_macro_curve": task_macro_curve,
        "task_macro_final": task_macro_curve[-1],
        "task_macro_average": sum(task_macro_curve) / len(task_macro_curve),
    }
