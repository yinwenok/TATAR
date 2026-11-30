"""Dependency-free reward helpers for TATAR (see paper, Sec. "Task-Aware RL").

Keeping the numeric cores free of torch/transformers makes them easy to unit
test and keeps the training file focused on data loading.  All scores here are
on the common 1-100 scale used by the paper.
"""

import math
import re
from typing import Dict, List, Optional, Sequence

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def parse_rating_from_completion(content: str) -> Optional[float]:
    """Extract a single numeric rating from ``<answer>...</answer>``.

    Tolerates whitespace/newlines and code fences, and rejects answers with
    more than one number or any non-numeric text.
    """
    if not isinstance(content, str):
        return None

    match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL | re.IGNORECASE)
    if not match:
        return None

    ans = match.group(1).strip()
    ans = re.sub(r"^```(?:text)?\s*", "", ans, flags=re.IGNORECASE).strip()
    ans = re.sub(r"\s*```$", "", ans).strip()

    nums = _NUM_RE.findall(ans)
    if len(nums) != 1:
        return None
    if _NUM_RE.sub("", ans).strip() != "":
        return None
    try:
        return float(nums[0])
    except ValueError:
        return None


def is_valid_completion(content: str) -> bool:
    """Format validity shared by R_fmt and by both scoring rewards.

    Exactly one <think>...</think> field followed by exactly one <answer> field
    with a single in-range number, matching the paper's "exactly one valid
    <think>/<answer> pair".  The scoring rewards consult this check because the
    trainer sums reward functions, so a malformed completion must receive zero
    task reward to match R = R_fmt * (1 + R_task) in Eq. (10).
    """
    if not isinstance(content, str):
        return False
    if len(ANSWER_TAG_RE.findall(content)) != 1:
        return False
    pred = parse_rating_from_completion(content)
    if pred is None or not (0.0 <= pred <= 100.0):
        return False
    lowered = content.lower()
    if lowered.count("<think>") != 1 or lowered.count("</think>") != 1:
        return False
    if lowered.index("<think>") > lowered.index("<answer>"):
        return False
    return True


# Task names used by the dataset ("iqa_score" / "iaa_score").  The specs are
# comma-separated substrings so that the reward form can be swapped for the
# controlled ablations (e.g. "iqa,iaa" or "" for none).
_TASK_ALIASES = {
    "iqa": ("iqa", "quality"),
    "iaa": ("iaa", "aesth"),
}


def task_kind(name: object) -> Optional[str]:
    """Map a dataset task label to 'iqa' / 'iaa' (None when unknown)."""
    text = str(name).lower()
    if any(alias in text for alias in _TASK_ALIASES["iqa"]):
        return "iqa"
    if any(alias in text for alias in _TASK_ALIASES["iaa"]):
        return "iaa"
    return None


def task_enabled(spec: Optional[str], task: object) -> bool:
    """Whether the reward form selected by ``spec`` applies to ``task``."""
    if not spec:
        return False
    kind = task_kind(task)
    if kind is None:
        return False
    aliases = _TASK_ALIASES[kind]
    for item in str(spec).split(","):
        item = item.strip().lower()
        if item and (item == kind or item in aliases):
            return True
    return False


def reward_stride(values, n_completions: int, default=None):
    """Align per-sample metadata with the per-completion batch.

    The trainer repeats every dataset column G times before calling the reward
    functions, so ``len(values) == len(completions) * G``.  Already-aligned
    metadata is accepted as well.
    """
    try:
        vals = list(values)
    except TypeError:
        return [values] * n_completions
    if not vals:
        return [default] * n_completions
    stride = max(1, len(vals) // n_completions) if n_completions else 1
    vals = vals[::stride]
    if len(vals) < n_completions:
        vals = vals + [default] * (n_completions - len(vals))
    return vals[:n_completions]


def local_group_ids(tasks, gts, paths, stride: int):
    """Group completions that belong to the same sampled prompt/image.

    With G repeated samples per prompt, ``stride == G`` and completions
    ``i // G`` form one group.  The run-length fallback keeps the grouping
    correct when already-aligned metadata is passed.
    """
    n = len(tasks)
    if stride > 1:
        return [i // stride for i in range(n)]
    ids = []
    gid = -1
    prev = None
    for i in range(n):
        key = (tasks[i], gts[i], paths[i])
        if i == 0 or key != prev:
            gid += 1
            prev = key
        ids.append(gid)
    return ids


def gaussian_width(
    rating_std: Optional[float],
    tau_tol: float = 8.75,
    eta: float = 0.5,
    c: float = 1.0,
    floor_override: Optional[float] = None,
) -> float:
    """Eq. (8): omega_0 = max(tau_tol / sqrt(-2 ln eta), c * s_hat(I)).

    ``rating_std`` is the standard deviation of the individual human ratings on
    the 1-100 scale.  It is unavailable for ArtiMuse-10K, in which case the
    tolerance floor is used (the fixed width 7.4 reported for the IAA Gaussian
    control).  The width depends only on annotation dispersion, never on the
    prediction error.

    ``floor_override`` replaces the floor derived from tau_tol/eta.  It exists
    for the reward-scale control experiment: set it to the ranking scale
    ``tau_a`` so that the two reward forms are compared under the same scale
    instead of the defaults 7.4 vs. 15.0.
    """
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must be in (0, 1), got {eta}")
    if floor_override is not None:
        floor = float(floor_override)
    else:
        floor = tau_tol / math.sqrt(-2.0 * math.log(eta))
    if rating_std is None:
        return floor
    try:
        std = float(rating_std)
    except (TypeError, ValueError):
        return floor
    if not math.isfinite(std) or std <= 0.0:
        return floor
    return max(floor, float(c) * std)


def gaussian_score_reward(pred: float, gt: float, width: float) -> float:
    """Eq. (8): exp(-(S - S_hat)^2 / (2 omega_0^2))."""
    diff = float(pred) - float(gt)
    return math.exp(-(diff * diff) / (2.0 * width * width))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clip_prob(p: float, eps: float) -> float:
    return min(1.0 - eps, max(eps, float(p)))


def bernoulli_kl(p: float, q: float, eps: float = 1e-3) -> float:
    """D_KL(Ber(p) || Ber(q)) with both probabilities clipped to [eps, 1-eps]."""
    p = _clip_prob(p, eps)
    q = _clip_prob(q, eps)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def soft_preference(score_i: float, score_j: float, tau: float) -> float:
    """Bradley-Terry preference sigma((S_i - S_j) / tau)."""
    return _sigmoid((float(score_i) - float(score_j)) / float(tau))


def pairwise_rank_rewards(
    groups: Sequence[Dict[str, object]],
    tau_a: float = 15.0,
    eps_p: float = 1e-3,
    weight_threshold: float = 1e-6,
) -> List[List[float]]:
    """Eq. (9): KL-based pairwise ranking reward, one list per group.

    ``groups`` is a list of ``{"gt": float, "preds": [float | None, ...]}``.
    ``None`` marks an invalid completion (malformed or out of range); it gets
    reward 0 and never enters ``bar m_j``.  Groups are the aesthetic images in
    the same generation batch; callers pass one task's groups at a time.

    A valid completion of image i receives

        R_rank = exp(- sum_j w_ij D_KL(Ber(p_gt^ij) || Ber(p_hat^ij)) / sum_j w_ij)

    with ``w_ij = |2 p_gt^ij - 1|``.  When image i has no valid partner, the
    term is held constant across its group (=1 for valid completions) so that
    group advantages are driven only by format validity.
    """
    means: List[Optional[float]] = []
    for group in groups:
        valid = [float(p) for p in group["preds"] if p is not None]
        means.append(sum(valid) / len(valid) if valid else None)

    out: List[List[float]] = []
    for i, group in enumerate(groups):
        n = len(group["preds"])
        rewards = [0.0] * n
        gt_i = group.get("gt", None)
        partners = [
            j
            for j, mean_j in enumerate(means)
            if j != i and mean_j is not None and groups[j].get("gt") is not None
        ]
        for k, pred in enumerate(group["preds"]):
            if pred is None:
                continue
            if gt_i is None or not partners:
                rewards[k] = 1.0
                continue
            loss_sum = 0.0
            weight_sum = 0.0
            for j in partners:
                p_gt = soft_preference(gt_i, groups[j]["gt"], tau_a)
                p_hat = soft_preference(pred, means[j], tau_a)
                w = abs(2.0 * p_gt - 1.0)
                loss_sum += w * bernoulli_kl(p_gt, p_hat, eps_p)
                weight_sum += w
            if weight_sum < weight_threshold:
                rewards[k] = 1.0
            else:
                rewards[k] = math.exp(-loss_sum / weight_sum)
        out.append(rewards)
    return out
