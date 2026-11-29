from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class McNemarResult:
    """Paired McNemar significance test result comparing System A vs. System B."""

    n_total: int
    n_both_correct: int
    n_a_only_correct: int
    n_b_only_correct: int
    n_both_wrong: int
    chi2_cc_statistic: float
    chi2_cc_p_value: float
    exact_p_value: float
    p_value: float
    method: Literal["exact_binomial", "chi2_cc"]
    alpha: float = 0.05

    @property
    def discordant_count(self) -> int:
        return self.n_a_only_correct + self.n_b_only_correct

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_both_correct": self.n_both_correct,
            "n_a_only_correct": self.n_a_only_correct,
            "n_b_only_correct": self.n_b_only_correct,
            "n_both_wrong": self.n_both_wrong,
            "discordant_count": self.discordant_count,
            "chi2_cc_statistic": round(self.chi2_cc_statistic, 6),
            "chi2_cc_p_value": round(self.chi2_cc_p_value, 8),
            "exact_p_value": round(self.exact_p_value, 8),
            "p_value": round(self.p_value, 8),
            "method": self.method,
            "alpha": self.alpha,
            "significant": self.significant,
        }


@dataclass(frozen=True, slots=True)
class BootstrapCIResult:
    """Paired bootstrap confidence interval and two-sided p-value for `metric(A) - metric(B)`."""

    score_a: float
    score_b: float
    observed_delta: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_items: int
    n_resamples: int
    confidence_level: float
    seed: int
    alpha: float = 0.05

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_a": round(self.score_a, 6),
            "score_b": round(self.score_b, 6),
            "observed_delta": round(self.observed_delta, 6),
            "ci_lower": round(self.ci_lower, 6),
            "ci_upper": round(self.ci_upper, 6),
            "p_value": round(self.p_value, 8),
            "n_items": self.n_items,
            "n_resamples": self.n_resamples,
            "confidence_level": self.confidence_level,
            "seed": self.seed,
            "alpha": self.alpha,
            "significant": self.significant,
        }


def _exact_binomial_two_sided_p(b: int, c: int) -> float:
    """Exact two-sided binomial p-value under `H0: p = 0.5` for `n = b + c`."""
    n = b + c
    if n == 0:
        return 1.0
    k_min = min(b, c)
    # Sum probabilities in log/scaled space using math.comb to avoid float underflow on large n
    denom = 1 << n
    tail_num = sum(math.comb(n, k) for k in range(k_min + 1))
    p = 2.0 * (tail_num / denom)
    return min(1.0, max(0.0, p))


def _chi2_df1_sf(x: float) -> float:
    """Survival function `P(Chi2_1 >= x)` using exact relation `erfc(sqrt(x / 2))`."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


def mcnemar_test(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
    *,
    method: Literal["exact_binomial", "chi2_cc"] = "exact_binomial",
    alpha: float = 0.05,
) -> McNemarResult:
    """Perform paired McNemar's test on aligned boolean outcomes across `N` queries.

    Computes both the exact two-sided binomial p-value (default primary `p_value`,
    accurate at all sample sizes) and Edwards' continuity-corrected chi-square statistic.
    """
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(
            f"Paired outcomes must have equal length, got {len(outcomes_a)} vs {len(outcomes_b)}."
        )

    both_ok = 0
    a_only = 0
    b_only = 0
    both_bad = 0

    for ok_a, ok_b in zip(outcomes_a, outcomes_b, strict=True):
        if ok_a and ok_b:
            both_ok += 1
        elif ok_a and not ok_b:
            a_only += 1
        elif not ok_a and ok_b:
            b_only += 1
        else:
            both_bad += 1

    discordant = a_only + b_only
    if discordant == 0:
        chi2_cc = 0.0
        chi2_p = 1.0
    else:
        num = max(0.0, abs(a_only - b_only) - 1.0)
        chi2_cc = (num * num) / discordant
        chi2_p = _chi2_df1_sf(chi2_cc)

    exact_p = _exact_binomial_two_sided_p(a_only, b_only)
    primary_p = exact_p if method == "exact_binomial" else chi2_p

    return McNemarResult(
        n_total=len(outcomes_a),
        n_both_correct=both_ok,
        n_a_only_correct=a_only,
        n_b_only_correct=b_only,
        n_both_wrong=both_bad,
        chi2_cc_statistic=chi2_cc,
        chi2_cc_p_value=chi2_p,
        exact_p_value=exact_p,
        p_value=primary_p,
        method=method,
        alpha=alpha,
    )


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile for `q` in `[0.0, 1.0]`."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _two_sided_bootstrap_p_value(boot_deltas: Sequence[float], observed_delta: float) -> float:
    """Compute two-sided paired bootstrap p-value via centered shift under `H0: delta = 0`."""
    b_count = len(boot_deltas)
    if b_count == 0 or observed_delta == 0.0:
        return 1.0
    mean_boot = sum(boot_deltas) / b_count
    target = abs(observed_delta)
    extreme = sum(1 for d in boot_deltas if abs(d - mean_boot) >= target)
    return min(1.0, (extreme + 1) / (b_count + 1))


def paired_bootstrap_test(
    items_a: Sequence[T],
    items_b: Sequence[T],
    metric_fn: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCIResult:
    """Paired bootstrap resampling (`B = 10,000` default) for arbitrary corpus-level metrics.

    Supports non-linear corpus metrics such as micro/macro `Pairwise F1`,
    `Major-Severity FNR`, `Severity Macro-F1`, `Balanced Accuracy`, and `MCC`.
    """
    n = len(items_a)
    if n != len(items_b):
        raise ValueError(
            f"Paired inputs must have equal length, got {n} vs {len(items_b)}."
        )
    if n == 0:
        raise ValueError("Cannot run paired_bootstrap_test on empty sequences.")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}."
        )

    score_a = float(metric_fn(items_a))
    score_b = float(metric_fn(items_b))
    observed_delta = score_a - score_b

    rng = random.Random(seed)
    indices = range(n)
    deltas: list[float] = []

    for _ in range(n_resamples):
        sampled_idx = rng.choices(indices, k=n)
        sub_a = [items_a[i] for i in sampled_idx]
        sub_b = [items_b[i] for i in sampled_idx]
        deltas.append(float(metric_fn(sub_a)) - float(metric_fn(sub_b)))

    deltas.sort()
    tail = (1.0 - confidence_level) / 2.0
    ci_lower = _percentile(deltas, tail)
    ci_upper = _percentile(deltas, 1.0 - tail)
    p_val = _two_sided_bootstrap_p_value(deltas, observed_delta)

    return BootstrapCIResult(
        score_a=score_a,
        score_b=score_b,
        observed_delta=observed_delta,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value=p_val,
        n_items=n,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
        alpha=alpha,
    )


def paired_bootstrap_mean_diff(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCIResult:
    """Fast O(N * B) paired bootstrap for per-query scalar means (latency, tokens, per-query F1)."""
    n = len(values_a)
    if n != len(values_b):
        raise ValueError(
            f"Paired value sequences must have equal length, got {n} vs {len(values_b)}."
        )
    if n == 0:
        raise ValueError("Cannot run paired_bootstrap_mean_diff on empty sequences.")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}."
        )

    mean_a = sum(values_a) / n
    mean_b = sum(values_b) / n
    observed_delta = mean_a - mean_b
    diffs = [float(a) - float(b) for a, b in zip(values_a, values_b, strict=True)]

    rng = random.Random(seed)
    deltas: list[float] = []
    inv_n = 1.0 / n
    for _ in range(n_resamples):
        deltas.append(sum(rng.choices(diffs, k=n)) * inv_n)

    deltas.sort()
    tail = (1.0 - confidence_level) / 2.0
    ci_lower = _percentile(deltas, tail)
    ci_upper = _percentile(deltas, 1.0 - tail)
    p_val = _two_sided_bootstrap_p_value(deltas, observed_delta)

    return BootstrapCIResult(
        score_a=mean_a,
        score_b=mean_b,
        observed_delta=observed_delta,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value=p_val,
        n_items=n,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
        alpha=alpha,
    )
