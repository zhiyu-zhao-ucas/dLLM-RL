import ast
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import ListConfig, OmegaConf
from transformers import AutoTokenizer

from train.utils import get_config


DEFAULT_METRIC_MODES = ["sample_value_adv", "gae_like", "return_value_only"]
DEFAULT_COMPARISON_KINDS = ["plain", "rb_aware"]
EPS = 1e-8
ERROR_CUE_PATTERNS = [
    "wait",
    "mistake",
    "wrong",
    "error",
    "incorrect",
    "let me correct",
    "correction",
    "i was wrong",
    "that is wrong",
    "rethink",
    "double-check",
    "double check",
]


@dataclass
class SampleView:
    sample_index: int
    task_id: str
    prompt: str
    response: str
    reward_raw: Any
    scalar_reward: float
    step_map: List[int]
    rb_branch: Optional[Dict[str, Any]]
    response_length: int
    response_token_ids: List[int]
    token_rewards: List[float]
    step_ranks: List[int]
    step_to_rank: Dict[int, int]
    positions_by_rank: Dict[int, List[int]]
    step_rewards: List[float]
    plain_returns: List[float]
    rb_returns: List[float]
    is_main_branch: bool = False
    branch_prob: float = 1.0
    expansion_pos: Optional[int] = None
    expansion_rank: Optional[int] = None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _normalize_task_id(value: Any, sample_index: int) -> str:
    if value is None:
        return f"sample-{sample_index}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _normalize_step_map(item: Dict[str, Any], sample_index: int) -> List[int]:
    raw_step_map = item.get("step_map")
    if raw_step_map is None:
        raw_step_map = []
    if not isinstance(raw_step_map, list):
        raw_step_map = list(raw_step_map)

    step_map = []
    for idx, value in enumerate(raw_step_map):
        try:
            step_map.append(int(value))
        except (TypeError, ValueError):
            step_map.append(idx)

    if step_map:
        return step_map

    reward_raw = item.get("reward", 0.0)
    if isinstance(reward_raw, (list, tuple)):
        return list(range(len(reward_raw)))
    return [0]


def _normalize_token_rewards(reward_raw: Any, token_count: int) -> Tuple[List[float], float]:
    if isinstance(reward_raw, (list, tuple)):
        token_rewards = [_safe_float(x) for x in reward_raw]
        if len(token_rewards) < token_count:
            token_rewards.extend([0.0] * (token_count - len(token_rewards)))
        else:
            token_rewards = token_rewards[:token_count]
        scalar_reward = float(sum(token_rewards))
        return token_rewards, scalar_reward

    scalar_reward = _safe_float(reward_raw)
    return [], scalar_reward


def _normalize_response_token_ids(item: Dict[str, Any]) -> List[int]:
    raw_ids = item.get("response_token_ids")
    if raw_ids is None:
        return []
    if not isinstance(raw_ids, list):
        raw_ids = list(raw_ids)
    token_ids: List[int] = []
    for value in raw_ids:
        try:
            token_ids.append(int(value))
        except (TypeError, ValueError):
            continue
    return token_ids


def _build_step_index(step_map: List[int]) -> Tuple[List[int], Dict[int, int], Dict[int, List[int]]]:
    uniq_steps = sorted(set(step_map))
    step_to_rank = {step_id: rank for rank, step_id in enumerate(uniq_steps)}
    positions_by_rank: Dict[int, List[int]] = defaultdict(list)
    for pos, step_id in enumerate(step_map):
        positions_by_rank[step_to_rank[step_id]].append(pos)
    return uniq_steps, step_to_rank, dict(positions_by_rank)


def _build_step_rewards(step_map: List[int], positions_by_rank: Dict[int, List[int]], reward_raw: Any, scalar_reward: float) -> List[float]:
    step_rewards = [0.0] * len(positions_by_rank)
    if isinstance(reward_raw, (list, tuple)):
        token_rewards = [_safe_float(x) for x in reward_raw]
        for rank, positions in positions_by_rank.items():
            vals = []
            for pos in positions:
                vals.append(token_rewards[pos] if pos < len(token_rewards) else 0.0)
            step_rewards[rank] = float(sum(vals) / max(1, len(vals)))
        return step_rewards

    if step_rewards:
        step_rewards[-1] = scalar_reward
    return step_rewards


def _compute_returns(step_rewards: List[float], gamma: float) -> List[float]:
    returns = [0.0] * len(step_rewards)
    running = 0.0
    for idx in range(len(step_rewards) - 1, -1, -1):
        running = step_rewards[idx] + gamma * running
        returns[idx] = float(running)
    return returns


def _build_sample(item: Dict[str, Any], sample_index: int) -> SampleView:
    step_map = _normalize_step_map(item, sample_index)
    token_rewards, scalar_reward = _normalize_token_rewards(item.get("reward", 0.0), len(step_map))
    if not token_rewards:
        token_rewards = [0.0] * len(step_map)
        if step_map:
            last_step = max(step_map)
            for pos, step_id in enumerate(step_map):
                if step_id == last_step:
                    token_rewards[pos] = scalar_reward
    step_ranks, step_to_rank, positions_by_rank = _build_step_index(step_map)
    step_rewards = _build_step_rewards(step_map, positions_by_rank, item.get("reward", 0.0), scalar_reward)
    response_length = int(item.get("response_length", len(step_map)))
    response_token_ids = _normalize_response_token_ids(item)
    rb_branch = item.get("rb_branch") if isinstance(item.get("rb_branch"), dict) else None

    sample = SampleView(
        sample_index=sample_index,
        task_id=_normalize_task_id(item.get("task_id"), sample_index),
        prompt=str(item.get("prompt", "")),
        response=str(item.get("response", "")),
        reward_raw=item.get("reward", 0.0),
        scalar_reward=scalar_reward,
        step_map=step_map,
        rb_branch=rb_branch,
        response_length=response_length,
        response_token_ids=response_token_ids,
        token_rewards=token_rewards,
        step_ranks=step_ranks,
        step_to_rank=step_to_rank,
        positions_by_rank=positions_by_rank,
        step_rewards=step_rewards,
        plain_returns=_compute_returns(step_rewards, gamma=1.0),
        rb_returns=[],
    )

    if rb_branch is not None:
        sample.is_main_branch = bool(rb_branch.get("is_main_branch", False))
        sample.branch_prob = max(0.0, _safe_float(rb_branch.get("branch_prob", 1.0), default=1.0))
        expansion_pos = rb_branch.get("t", rb_branch.get("expansion_t", None))
        if expansion_pos is not None:
            try:
                expansion_pos = int(expansion_pos)
            except (TypeError, ValueError):
                expansion_pos = None
        if expansion_pos is not None and 0 <= expansion_pos < len(step_map):
            sample.expansion_pos = expansion_pos
            sample.expansion_rank = sample.step_to_rank.get(step_map[expansion_pos])

    return sample


def _load_samples(input_path: Path, gamma: float) -> Tuple[List[SampleView], Dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, list):
        raise ValueError(f"Expected a list in {input_path}, got {type(raw_data).__name__}")

    samples = [_build_sample(item, idx) for idx, item in enumerate(raw_data)]
    for sample in samples:
        sample.plain_returns = _compute_returns(sample.step_rewards, gamma=gamma)
        sample.rb_returns = list(sample.plain_returns)

    metadata = {
        "input_path": str(input_path),
        "num_samples": len(samples),
        "num_tasks": len({sample.task_id for sample in samples}),
        "has_any_rb_branch": any(sample.rb_branch is not None for sample in samples),
    }
    return samples, metadata


def _group_by_task(samples: Iterable[SampleView]) -> Dict[str, List[SampleView]]:
    grouped: Dict[str, List[SampleView]] = defaultdict(list)
    for sample in samples:
        grouped[sample.task_id].append(sample)
    return dict(grouped)


def _compute_rb_returns_for_group(group: List[SampleView], gamma: float) -> Dict[str, Any]:
    for sample in group:
        sample.rb_returns = list(sample.plain_returns)

    if not group:
        return {"has_rb_branch_info": False, "main_sample_index": None, "num_side_branches": 0}

    main_sample: Optional[SampleView] = None
    for sample in group:
        if sample.is_main_branch:
            main_sample = sample
            break
    if main_sample is None:
        main_sample = group[0]
        main_sample.is_main_branch = True

    has_rb_branch_info = any(sample.rb_branch is not None for sample in group)
    if not has_rb_branch_info or len(group) <= 1:
        return {
            "has_rb_branch_info": has_rb_branch_info,
            "main_sample_index": main_sample.sample_index,
            "num_side_branches": max(0, len(group) - 1),
        }

    expansion_returns: Dict[int, float] = defaultdict(float)
    expansion_probs: Dict[int, float] = defaultdict(float)

    for sample in group:
        if sample.sample_index == main_sample.sample_index or sample.rb_branch is None:
            continue
        if sample.expansion_pos is None or sample.expansion_rank is None:
            continue
        step_id = sample.step_map[sample.expansion_pos]
        main_rank = main_sample.step_to_rank.get(step_id)
        branch_rank = sample.step_to_rank.get(step_id)
        if main_rank is None or branch_rank is None:
            continue

        prob = max(0.0, _safe_float(sample.branch_prob, default=0.0))
        if prob <= 0.0:
            continue

        expansion_returns[main_rank] += prob * sample.plain_returns[branch_rank]
        expansion_probs[main_rank] += prob

    if not expansion_returns:
        return {
            "has_rb_branch_info": has_rb_branch_info,
            "main_sample_index": main_sample.sample_index,
            "num_side_branches": max(0, len(group) - 1),
        }

    main_rb_returns = [0.0] * len(main_sample.step_rewards)
    for rank in range(len(main_sample.step_rewards) - 1, -1, -1):
        if rank + 1 < len(main_sample.step_rewards):
            next_plain = main_rb_returns[rank + 1]
        else:
            next_plain = 0.0

        if (rank + 1) in expansion_returns:
            side_mass = expansion_probs[rank + 1]
            residual = max(0.0, 1.0 - side_mass)
            expected_next = expansion_returns[rank + 1] + residual * next_plain
        else:
            expected_next = next_plain

        main_rb_returns[rank] = main_sample.step_rewards[rank] + gamma * expected_next

    main_sample.rb_returns = main_rb_returns
    return {
        "has_rb_branch_info": has_rb_branch_info,
        "main_sample_index": main_sample.sample_index,
        "num_side_branches": max(0, len(group) - 1),
        "expansion_probs": {str(k): float(v) for k, v in expansion_probs.items()},
    }


def _compute_step_values(returns: List[float], gamma: float) -> List[float]:
    values = [0.0] * len(returns)
    for idx in range(len(returns)):
        values[idx] = gamma * returns[idx + 1] if idx + 1 < len(returns) else 0.0
    return values


def _compute_gae_adv(step_rewards: List[float], step_values: List[float], gamma: float, lam: float) -> List[float]:
    deltas = [0.0] * len(step_rewards)
    for idx in range(len(step_rewards)):
        next_value = step_values[idx + 1] if idx + 1 < len(step_values) else 0.0
        deltas[idx] = step_rewards[idx] + gamma * next_value - step_values[idx]

    advantages = [0.0] * len(step_rewards)
    running = 0.0
    for idx in range(len(step_rewards) - 1, -1, -1):
        running = deltas[idx] + gamma * lam * running
        advantages[idx] = running
    return advantages


def _token_is_active(sample: SampleView, comparison_kind: str, token_pos: int) -> bool:
    if comparison_kind != "rb_aware":
        return True
    if sample.is_main_branch or sample.expansion_pos is None:
        return True
    return token_pos >= sample.expansion_pos


def _metric_payload(
    sample: SampleView,
    comparison_kind: str,
    metric_mode: str,
    gamma: float,
    lam: float,
) -> Dict[str, List[float]]:
    returns = sample.plain_returns if comparison_kind == "plain" else sample.rb_returns
    values = _compute_step_values(returns, gamma=gamma)

    if metric_mode == "sample_value_adv":
        advantages = [ret - val for ret, val in zip(returns, values)]
    elif metric_mode == "gae_like":
        advantages = _compute_gae_adv(sample.step_rewards, values, gamma=gamma, lam=lam)
    elif metric_mode == "return_value_only":
        advantages = [0.0] * len(returns)
    else:
        raise ValueError(f"Unsupported metric mode: {metric_mode}")

    return {
        "return_hat": returns,
        "value_hat": values,
        "adv_hat": advantages,
    }


def _detail_records_for_sample(
    sample: SampleView,
    comparison_kind: str,
    metric_mode: str,
    gamma: float,
    lam: float,
) -> List[Dict[str, Any]]:
    metrics = _metric_payload(sample, comparison_kind, metric_mode, gamma=gamma, lam=lam)
    records: List[Dict[str, Any]] = []

    for step_rank, token_positions in sample.positions_by_rank.items():
        base_return = metrics["return_hat"][step_rank]
        base_value = metrics["value_hat"][step_rank]
        base_adv = metrics["adv_hat"][step_rank]

        for token_pos in token_positions:
            active = _token_is_active(sample, comparison_kind, token_pos)
            reward = sample.token_rewards[token_pos] if token_pos < len(sample.token_rewards) else 0.0

            return_hat = base_return
            adv_hat = base_adv
            if not active and comparison_kind == "rb_aware":
                return_hat = base_value
                adv_hat = 0.0

            record = {
                "comparison_kind": comparison_kind,
                "metric_mode": metric_mode,
                "task_id": sample.task_id,
                "sample_index": sample.sample_index,
                "is_main_branch": sample.is_main_branch,
                "branch_prob": float(sample.branch_prob),
                "step_rank": int(step_rank),
                "step_id": int(sample.step_ranks[step_rank]),
                "token_pos": int(token_pos),
                "active_for_training": bool(active),
                "reward": float(reward),
                "return_hat": float(return_hat),
                "value_hat": float(base_value),
                "adv_hat": None if metric_mode == "return_value_only" else float(adv_hat),
                "response_length": int(sample.response_length),
            }
            records.append(record)

    return records


def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _std(values: List[float], mean_value: Optional[float] = None) -> float:
    if len(values) <= 1:
        return 0.0
    if mean_value is None:
        mean_value = _mean(values)
    return float(math.sqrt(sum((x - mean_value) ** 2 for x in values) / len(values)))


def _corr(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) <= 1:
        return None
    mx = _mean(x)
    my = _mean(y)
    vx = sum((v - mx) ** 2 for v in x)
    vy = sum((v - my) ** 2 for v in y)
    if vx <= EPS or vy <= EPS:
        return None
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return float(cov / math.sqrt(vx * vy))


def _metric_stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": None,
            "max": None,
        }
    mean_value = _mean(values)
    return {
        "count": len(values),
        "mean": mean_value,
        "std": _std(values, mean_value),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _build_task_summaries(samples: List[SampleView], records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    response_lengths_by_task: Dict[str, List[int]] = defaultdict(list)
    has_rb_by_task: Dict[str, bool] = defaultdict(bool)
    sample_count_by_task: Dict[str, int] = defaultdict(int)
    for sample in samples:
        response_lengths_by_task[sample.task_id].append(sample.response_length)
        has_rb_by_task[sample.task_id] = has_rb_by_task[sample.task_id] or sample.rb_branch is not None
        sample_count_by_task[sample.task_id] += 1

    metrics_by_task: Dict[str, Dict[Tuple[str, str], Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for record in records:
        if not record["active_for_training"]:
            continue
        task_bucket = metrics_by_task[record["task_id"]][(record["metric_mode"], record["comparison_kind"])]
        task_bucket["reward"].append(record["reward"])
        task_bucket["return_hat"].append(record["return_hat"])
        task_bucket["value_hat"].append(record["value_hat"])
        if record["adv_hat"] is not None:
            task_bucket["adv_hat"].append(record["adv_hat"])

    task_summaries: List[Dict[str, Any]] = []
    for task_id in sorted(sample_count_by_task):
        entry = {
            "task_id": task_id,
            "sample_count": sample_count_by_task[task_id],
            "has_rb_branch_info": has_rb_by_task[task_id],
            "response_length_mean": _mean(response_lengths_by_task[task_id]),
            "comparisons": {},
        }
        for (metric_mode, comparison_kind), metric_lists in metrics_by_task.get(task_id, {}).items():
            metric_entry = {
                "reward": _metric_stats(metric_lists["reward"]),
                "return_hat": _metric_stats(metric_lists["return_hat"]),
                "value_hat": _metric_stats(metric_lists["value_hat"]),
            }
            if metric_mode != "return_value_only":
                metric_entry["adv_hat"] = _metric_stats(metric_lists["adv_hat"])
            entry["comparisons"][f"{metric_mode}:{comparison_kind}"] = metric_entry
        task_summaries.append(entry)

    return task_summaries


def _paired_delta_summary(records: List[Dict[str, Any]], metric_modes: List[str]) -> Dict[str, Any]:
    keyed: Dict[Tuple[str, int, int, str, str], Dict[str, Any]] = {}
    for record in records:
        key = (
            record["task_id"],
            record["sample_index"],
            record["token_pos"],
            record["metric_mode"],
            "active_only" if record["active_for_training"] else "inactive",
        )
        keyed.setdefault(key, {})[record["comparison_kind"]] = record

    summary: Dict[str, Any] = {}
    for metric_mode in metric_modes:
        plain_values: Dict[str, List[float]] = defaultdict(list)
        rb_values: Dict[str, List[float]] = defaultdict(list)
        delta_values: Dict[str, List[float]] = defaultdict(list)

        for key, bucket in keyed.items():
            if key[3] != metric_mode or "plain" not in bucket or "rb_aware" not in bucket:
                continue
            plain = bucket["plain"]
            rb = bucket["rb_aware"]
            if not plain["active_for_training"] and not rb["active_for_training"]:
                continue

            for metric_name in ("reward", "return_hat", "value_hat", "adv_hat"):
                if metric_name == "adv_hat" and metric_mode == "return_value_only":
                    continue
                plain_value = plain[metric_name]
                rb_value = rb[metric_name]
                if plain_value is None or rb_value is None:
                    continue
                plain_values[metric_name].append(plain_value)
                rb_values[metric_name].append(rb_value)
                delta_values[metric_name].append(rb_value - plain_value)

        metric_summary = {}
        for metric_name, deltas in delta_values.items():
            metric_summary[metric_name] = {
                "delta": _metric_stats(deltas),
                "plain": _metric_stats(plain_values[metric_name]),
                "rb_aware": _metric_stats(rb_values[metric_name]),
                "pearson": _corr(plain_values[metric_name], rb_values[metric_name]),
                "mean_abs_delta": _mean([abs(x) for x in deltas]) if deltas else 0.0,
                "max_abs_delta": max([abs(x) for x in deltas], default=0.0),
            }
        summary[metric_mode] = metric_summary

    return summary


def _build_same_sample_summary(
    samples: List[SampleView],
    records: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    metric_modes: List[str],
) -> Dict[str, Any]:
    overall: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for metric_mode in metric_modes:
        for comparison_kind in DEFAULT_COMPARISON_KINDS:
            active_records = [
                record
                for record in records
                if record["metric_mode"] == metric_mode
                and record["comparison_kind"] == comparison_kind
                and record["active_for_training"]
            ]
            metric_entry = {
                "reward": _metric_stats([record["reward"] for record in active_records]),
                "return_hat": _metric_stats([record["return_hat"] for record in active_records]),
                "value_hat": _metric_stats([record["value_hat"] for record in active_records]),
                "num_active_records": len(active_records),
            }
            if metric_mode != "return_value_only":
                metric_entry["adv_hat"] = _metric_stats(
                    [record["adv_hat"] for record in active_records if record["adv_hat"] is not None]
                )
            overall[metric_mode][comparison_kind] = metric_entry

    return {
        "metadata": metadata,
        "overall": overall,
        "paired_deltas": _paired_delta_summary(records, metric_modes=metric_modes),
        "task_summaries": _build_task_summaries(samples, records),
        "notes": {
            "rb_aware_without_branch_info_falls_back_to_plain": True,
            "side_branch_prefix_tokens_are_marked_inactive": True,
            "sample_value_adv_formula": "value_hat[t] = gamma * return_hat[t+1], adv_hat[t] = return_hat[t] - value_hat[t]",
            "gae_like_formula": "delta[t] = reward[t] + gamma * value_hat[t+1] - value_hat[t], A[t] = delta[t] + gamma * lam * A[t+1]",
        },
    }


def _aggregate_task_metrics(records: List[Dict[str, Any]], samples: List[SampleView]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    response_lengths_by_task: Dict[str, List[int]] = defaultdict(list)
    for sample in samples:
        response_lengths_by_task[sample.task_id].append(sample.response_length)

    task_metrics: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for record in records:
        if not record["active_for_training"]:
            continue
        key = f"{record['metric_mode']}:{record['comparison_kind']}"
        task_bucket = task_metrics[record["task_id"]][key]
        task_bucket["reward"].append(record["reward"])
        task_bucket["return_hat"].append(record["return_hat"])
        task_bucket["value_hat"].append(record["value_hat"])
        if record["adv_hat"] is not None:
            task_bucket["adv_hat"].append(record["adv_hat"])

    aggregated: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for task_id, by_key in task_metrics.items():
        for key, values in by_key.items():
            entry = {
                "reward_mean": _mean(values["reward"]),
                "return_hat_mean": _mean(values["return_hat"]),
                "value_hat_mean": _mean(values["value_hat"]),
                "response_length_mean": _mean(response_lengths_by_task.get(task_id, [])),
            }
            if values.get("adv_hat"):
                entry["adv_hat_mean"] = _mean(values["adv_hat"])
            aggregated[task_id][key] = entry
    return dict(aggregated)


def _build_cross_run_summary(
    primary_samples: List[SampleView],
    primary_records: List[Dict[str, Any]],
    primary_metadata: Dict[str, Any],
    compare_samples: List[SampleView],
    compare_records: List[Dict[str, Any]],
    compare_metadata: Dict[str, Any],
    metric_modes: List[str],
) -> Dict[str, Any]:
    primary_tasks = _aggregate_task_metrics(primary_records, primary_samples)
    compare_tasks = _aggregate_task_metrics(compare_records, compare_samples)

    primary_ids = set(primary_tasks)
    compare_ids = set(compare_tasks)
    matched_ids = sorted(primary_ids & compare_ids)

    paired_metrics: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for metric_mode in metric_modes:
        for comparison_kind in DEFAULT_COMPARISON_KINDS:
            key = f"{metric_mode}:{comparison_kind}"
            deltas: Dict[str, List[float]] = defaultdict(list)
            primary_vals: Dict[str, List[float]] = defaultdict(list)
            compare_vals: Dict[str, List[float]] = defaultdict(list)

            for task_id in matched_ids:
                primary_entry = primary_tasks.get(task_id, {}).get(key)
                compare_entry = compare_tasks.get(task_id, {}).get(key)
                if primary_entry is None or compare_entry is None:
                    continue
                for metric_name in ("reward_mean", "return_hat_mean", "value_hat_mean", "adv_hat_mean", "response_length_mean"):
                    if metric_name not in primary_entry or metric_name not in compare_entry:
                        continue
                    primary_value = primary_entry[metric_name]
                    compare_value = compare_entry[metric_name]
                    primary_vals[metric_name].append(primary_value)
                    compare_vals[metric_name].append(compare_value)
                    deltas[metric_name].append(primary_value - compare_value)

            metric_summary = {}
            for metric_name, delta_list in deltas.items():
                metric_summary[metric_name] = {
                    "delta": _metric_stats(delta_list),
                    "primary": _metric_stats(primary_vals[metric_name]),
                    "compare": _metric_stats(compare_vals[metric_name]),
                    "pearson": _corr(primary_vals[metric_name], compare_vals[metric_name]),
                }
            paired_metrics[metric_mode][comparison_kind] = metric_summary

    return {
        "primary_metadata": primary_metadata,
        "compare_metadata": compare_metadata,
        "task_coverage": {
            "primary_task_count": len(primary_ids),
            "compare_task_count": len(compare_ids),
            "matched_task_count": len(matched_ids),
            "primary_only_task_count": len(primary_ids - compare_ids),
            "compare_only_task_count": len(compare_ids - primary_ids),
            "match_rate_vs_primary": (len(matched_ids) / len(primary_ids)) if primary_ids else 0.0,
            "match_rate_vs_compare": (len(matched_ids) / len(compare_ids)) if compare_ids else 0.0,
            "primary_only_examples": sorted(list(primary_ids - compare_ids))[:10],
            "compare_only_examples": sorted(list(compare_ids - primary_ids))[:10],
        },
        "paired_task_metrics": paired_metrics,
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parse_metric_modes(raw_value: Any) -> List[str]:
    if raw_value is None:
        return list(DEFAULT_METRIC_MODES)
    if isinstance(raw_value, ListConfig):
        modes = [str(x) for x in list(raw_value)]
    elif isinstance(raw_value, (list, tuple)):
        modes = [str(x) for x in raw_value]
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if text.startswith("[") and text.endswith("]"):
            parsed = ast.literal_eval(text)
            if not isinstance(parsed, (list, tuple)):
                raise ValueError(f"analysis.metric_modes must parse to a list, got: {raw_value}")
            modes = [str(x) for x in parsed]
        else:
            modes = [x.strip() for x in text.split(",") if x.strip()]
    else:
        raise ValueError(f"Unsupported analysis.metric_modes type: {type(raw_value).__name__}")

    invalid = [mode for mode in modes if mode not in DEFAULT_METRIC_MODES]
    if invalid:
        raise ValueError(f"Unsupported metric modes: {invalid}")
    return modes


def _collect_records(samples: List[SampleView], metric_modes: List[str], gamma: float, lam: float) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    grouped = _group_by_task(samples)
    for task_id in sorted(grouped):
        _compute_rb_returns_for_group(grouped[task_id], gamma=gamma)
        for sample in grouped[task_id]:
            for metric_mode in metric_modes:
                for comparison_kind in DEFAULT_COMPARISON_KINDS:
                    records.extend(
                        _detail_records_for_sample(
                            sample,
                            comparison_kind=comparison_kind,
                            metric_mode=metric_mode,
                            gamma=gamma,
                            lam=lam,
                        )
                    )
    return records


def _model_tokenizer_path(config: Any) -> str:
    project_name = str(config.experiment.project)
    if int(config.experiment.current_epoch) == 1:
        return str(config.model.pretrained_model)

    optimized_dir = Path(project_name) / "ckpt" / str(config.model.optimized_name)
    if optimized_dir.exists():
        return str(optimized_dir)
    return str(config.model.pretrained_model)


def _token_ids_for_sample(sample: SampleView, tokenizer: Any) -> Tuple[List[int], str]:
    if sample.response_token_ids:
        return list(sample.response_token_ids), "saved_token_ids"
    return list(tokenizer.encode(sample.response, add_special_tokens=False)), "retokenized_response"


def _decode_segment(tokenizer: Any, token_ids: List[int]) -> str:
    if not token_ids:
        return ""
    return tokenizer.decode(token_ids, skip_special_tokens=False)


def _decode_visible_text(tokenizer: Any, token_ids: List[int], visible_mask: List[bool]) -> str:
    if not token_ids:
        return ""

    segments: List[str] = []
    current_ids: List[int] = []
    in_hidden = False
    for token_id, is_visible in zip(token_ids, visible_mask):
        if is_visible:
            if in_hidden:
                segments.append(" <MASK> ")
                in_hidden = False
            current_ids.append(token_id)
        else:
            if current_ids:
                segments.append(_decode_segment(tokenizer, current_ids))
                current_ids = []
            in_hidden = True
    if current_ids:
        segments.append(_decode_segment(tokenizer, current_ids))
    elif in_hidden:
        segments.append(" <MASK> ")

    text = "".join(segments).strip()
    return text if text else "<MASK>"


def _decode_new_text(tokenizer: Any, token_ids: List[int], new_mask: List[bool]) -> str:
    segment_ids = [token_id for token_id, is_new in zip(token_ids, new_mask) if is_new]
    return _decode_segment(tokenizer, segment_ids)


def _decode_prefix_text(tokenizer: Any, token_ids: List[int], visible_mask: List[bool]) -> str:
    prefix_ids: List[int] = []
    for token_id, is_visible in zip(token_ids, visible_mask):
        if not is_visible:
            break
        prefix_ids.append(token_id)
    return _decode_segment(tokenizer, prefix_ids)


def _sample_metrics_by_mode(sample: SampleView, metric_modes: List[str], gamma: float, lam: float) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    payload: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for metric_mode in metric_modes:
        payload[metric_mode] = {}
        for comparison_kind in DEFAULT_COMPARISON_KINDS:
            payload[metric_mode][comparison_kind] = _metric_payload(
                sample,
                comparison_kind=comparison_kind,
                metric_mode=metric_mode,
                gamma=gamma,
                lam=lam,
            )
    return payload


def _error_penalty_heuristic(
    *,
    visible_text: str,
    new_text: str,
    plain_return: float,
    rb_return: float,
    plain_adv: Optional[float],
    rb_adv: Optional[float],
    prev_rb_return: Optional[float],
    prev_rb_adv: Optional[float],
) -> Dict[str, Any]:
    combined_text = f"{visible_text}\n{new_text}".lower()
    matched_cues = [cue for cue in ERROR_CUE_PATTERNS if cue in combined_text]
    return_drop_vs_plain = rb_return < plain_return - 1e-8
    return_drop_vs_prev = prev_rb_return is not None and rb_return < prev_rb_return - 1e-8
    adv_drop_vs_plain = (
        plain_adv is not None
        and rb_adv is not None
        and rb_adv < plain_adv - 1e-8
    )
    adv_drop_vs_prev = (
        prev_rb_adv is not None
        and rb_adv is not None
        and rb_adv < prev_rb_adv - 1e-8
    )
    adv_negative = rb_adv is not None and rb_adv < -1e-8

    heuristic_penalized = bool(matched_cues) and (
        return_drop_vs_plain or return_drop_vs_prev or adv_drop_vs_plain or adv_drop_vs_prev or adv_negative
    )

    return {
        "matched_error_cues": matched_cues,
        "contains_error_cue": bool(matched_cues),
        "return_drop_vs_plain": bool(return_drop_vs_plain),
        "return_drop_vs_prev_rb": bool(return_drop_vs_prev),
        "adv_drop_vs_plain": bool(adv_drop_vs_plain),
        "adv_drop_vs_prev_rb": bool(adv_drop_vs_prev),
        "rb_adv_negative": bool(adv_negative),
        "heuristic_penalized": heuristic_penalized,
    }


def _selected_task_ids(samples: List[SampleView], config: Any) -> List[str]:
    override = OmegaConf.select(config, "analysis.step_text_task_id", default=None)
    if override is not None:
        return [str(override)]

    max_tasks = max(1, int(OmegaConf.select(config, "analysis.step_text_max_tasks", default=1)))
    grouped = _group_by_task(samples)
    ranked = sorted(
        grouped.keys(),
        key=lambda task_id: (
            not any(sample.rb_branch is not None for sample in grouped[task_id]),
            task_id,
        ),
    )
    return ranked[:max_tasks]


def _step_text_output_path(config: Any, output_prefix: str) -> Path:
    return Path(config.experiment.project) / "temp_data" / f"{output_prefix}-step_text.json"


def _build_step_text_payload(
    *,
    samples: List[SampleView],
    config: Any,
    metric_modes: List[str],
    gamma: float,
    lam: float,
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(_model_tokenizer_path(config), trust_remote_code=True)
    grouped = _group_by_task(samples)
    task_ids = _selected_task_ids(samples, config)
    sample_budget = OmegaConf.select(config, "analysis.step_text_sample_budget", default=None)
    sample_budget = None if sample_budget is None else max(1, int(sample_budget))

    tasks_payload: List[Dict[str, Any]] = []
    for task_id in task_ids:
        task_samples = grouped.get(task_id, [])
        if not task_samples:
            continue
        task_samples = sorted(task_samples, key=lambda x: x.sample_index)
        if sample_budget is not None:
            task_samples = task_samples[:sample_budget]

        sample_entries: List[Dict[str, Any]] = []
        for sample in task_samples:
            token_ids_raw, token_source = _token_ids_for_sample(sample, tokenizer)
            used_len = min(len(sample.step_map), len(token_ids_raw))
            token_ids = token_ids_raw[:used_len]
            step_map = sample.step_map[:used_len]
            token_rewards = sample.token_rewards[:used_len]
            positions_by_rank: Dict[int, List[int]] = defaultdict(list)
            uniq_steps = sorted(set(step_map))
            step_to_rank = {step_id: rank for rank, step_id in enumerate(uniq_steps)}
            for pos, step_id in enumerate(step_map):
                positions_by_rank[step_to_rank[step_id]].append(pos)

            temp_sample = SampleView(
                sample_index=sample.sample_index,
                task_id=sample.task_id,
                prompt=sample.prompt,
                response=sample.response,
                reward_raw=sample.reward_raw,
                scalar_reward=sample.scalar_reward,
                step_map=step_map,
                rb_branch=sample.rb_branch,
                response_length=sample.response_length,
                response_token_ids=token_ids,
                token_rewards=token_rewards,
                step_ranks=uniq_steps,
                step_to_rank=step_to_rank,
                positions_by_rank=dict(positions_by_rank),
                step_rewards=_build_step_rewards(step_map, dict(positions_by_rank), sample.reward_raw, sample.scalar_reward),
                plain_returns=_compute_returns(_build_step_rewards(step_map, dict(positions_by_rank), sample.reward_raw, sample.scalar_reward), gamma),
                rb_returns=[],
                is_main_branch=sample.is_main_branch,
                branch_prob=sample.branch_prob,
                expansion_pos=sample.expansion_pos if sample.expansion_pos is None or sample.expansion_pos < used_len else None,
                expansion_rank=None,
            )
            if temp_sample.expansion_pos is not None:
                temp_sample.expansion_rank = temp_sample.step_to_rank.get(temp_sample.step_map[temp_sample.expansion_pos])
            temp_sample.rb_returns = list(temp_sample.plain_returns if not sample.rb_returns else sample.rb_returns[: len(temp_sample.step_rewards)])
            if len(temp_sample.rb_returns) != len(temp_sample.step_rewards):
                temp_sample.rb_returns = list(temp_sample.plain_returns)

            per_mode_metrics = _sample_metrics_by_mode(temp_sample, metric_modes=metric_modes, gamma=gamma, lam=lam)
            step_entries: List[Dict[str, Any]] = []
            prev_rb_return: Dict[str, Optional[float]] = {mode: None for mode in metric_modes}
            prev_rb_adv: Dict[str, Optional[float]] = {mode: None for mode in metric_modes}

            for step_rank, step_id in enumerate(temp_sample.step_ranks):
                visible_mask = [token_step <= step_id for token_step in temp_sample.step_map]
                new_mask = [token_step == step_id for token_step in temp_sample.step_map]
                token_positions = temp_sample.positions_by_rank.get(step_rank, [])

                visible_text = _decode_visible_text(tokenizer, token_ids, visible_mask)
                newly_revealed_text = _decode_new_text(tokenizer, token_ids, new_mask)
                contiguous_prefix_text = _decode_prefix_text(tokenizer, token_ids, visible_mask)

                metrics_by_mode: Dict[str, Any] = {}
                heuristics_by_mode: Dict[str, Any] = {}
                for metric_mode in metric_modes:
                    plain_payload = per_mode_metrics[metric_mode]["plain"]
                    rb_payload = per_mode_metrics[metric_mode]["rb_aware"]
                    plain_adv = None if metric_mode == "return_value_only" else plain_payload["adv_hat"][step_rank]
                    rb_adv = None if metric_mode == "return_value_only" else rb_payload["adv_hat"][step_rank]

                    metrics_by_mode[metric_mode] = {
                        "plain": {
                            "reward": float(temp_sample.step_rewards[step_rank]),
                            "return_hat": float(plain_payload["return_hat"][step_rank]),
                            "value_hat": float(plain_payload["value_hat"][step_rank]),
                            "adv_hat": None if plain_adv is None else float(plain_adv),
                        },
                        "rb_aware": {
                            "reward": float(temp_sample.step_rewards[step_rank]),
                            "return_hat": float(rb_payload["return_hat"][step_rank]),
                            "value_hat": float(rb_payload["value_hat"][step_rank]),
                            "adv_hat": None if rb_adv is None else float(rb_adv),
                            "active_for_training": any(_token_is_active(temp_sample, "rb_aware", pos) for pos in token_positions),
                        },
                    }
                    heuristics_by_mode[metric_mode] = _error_penalty_heuristic(
                        visible_text=visible_text,
                        new_text=newly_revealed_text,
                        plain_return=float(plain_payload["return_hat"][step_rank]),
                        rb_return=float(rb_payload["return_hat"][step_rank]),
                        plain_adv=None if plain_adv is None else float(plain_adv),
                        rb_adv=None if rb_adv is None else float(rb_adv),
                        prev_rb_return=prev_rb_return[metric_mode],
                        prev_rb_adv=prev_rb_adv[metric_mode],
                    )
                    prev_rb_return[metric_mode] = float(rb_payload["return_hat"][step_rank])
                    prev_rb_adv[metric_mode] = None if rb_adv is None else float(rb_adv)

                step_entries.append(
                    {
                        "step_rank": int(step_rank),
                        "step_id": int(step_id),
                        "token_positions": token_positions,
                        "new_token_count": len(token_positions),
                        "visible_text": visible_text,
                        "newly_revealed_text": newly_revealed_text,
                        "contiguous_prefix_text": contiguous_prefix_text,
                        "metrics": metrics_by_mode,
                        "text_penalty_heuristic": heuristics_by_mode,
                    }
                )

            sample_entries.append(
                {
                    "sample_index": sample.sample_index,
                    "task_id": sample.task_id,
                    "is_main_branch": sample.is_main_branch,
                    "branch_prob": float(sample.branch_prob),
                    "rb_branch": sample.rb_branch,
                    "alignment": {
                        "token_id_source": token_source,
                        "raw_token_count": len(token_ids_raw),
                        "step_map_count": len(sample.step_map),
                        "used_token_count": used_len,
                    },
                    "response": sample.response,
                    "step_entries": step_entries,
                }
            )

        tasks_payload.append(
            {
                "task_id": task_id,
                "prompt": task_samples[0].prompt,
                "sample_count": len(sample_entries),
                "samples": sample_entries,
            }
        )

    return {
        "metadata": {
            "project": str(config.experiment.project),
            "current_epoch": int(config.experiment.current_epoch),
            "metric_modes": metric_modes,
            "tokenizer_path": _model_tokenizer_path(config),
            "selected_task_ids": task_ids,
            "step_text_sample_budget": sample_budget,
        },
        "notes": {
            "visible_text_uses_mask_placeholder_for_unrevealed_tokens": True,
            "heuristic_penalized_is_text_cue_based_and_not_a_ground_truth_label": True,
        },
        "tasks": tasks_payload,
    }


def _analysis_mode(config: Any) -> str:
    mode = str(OmegaConf.select(config, "analysis.mode", default="both"))
    if mode not in {"both", "same_sample", "cross_run"}:
        raise ValueError(f"Unsupported analysis.mode: {mode}")
    return mode


def _output_prefix(config: Any) -> str:
    default_prefix = f"rb_analysis-step{config.experiment.current_epoch}"
    return str(OmegaConf.select(config, "analysis.output_prefix", default=default_prefix))


def _primary_input_path(config: Any) -> Path:
    override = OmegaConf.select(config, "analysis.input_path", default=None)
    if override:
        return Path(str(override))
    return Path(config.experiment.project) / "temp_data" / f"{config.dataset.optimization_data}.json"


def _compare_input_path(config: Any) -> Path:
    override = OmegaConf.select(config, "analysis.compare_input_path", default=None)
    if override:
        return Path(str(override))

    compare_project = OmegaConf.select(config, "analysis.compare_project", default=None)
    if compare_project:
        return Path(str(compare_project)) / "temp_data" / f"{config.dataset.optimization_data}.json"

    raise ValueError("cross_run mode requires analysis.compare_input_path or analysis.compare_project")


def _write_cross_run_skip(path: Path, primary_metadata: Dict[str, Any], reason: str) -> None:
    _write_json(
        path,
        {
            "status": "skipped",
            "reason": reason,
            "primary_metadata": primary_metadata,
        },
    )


def main() -> None:
    config = get_config()
    gamma = float(OmegaConf.select(config, "training.gam", default=1.0))
    lam = float(OmegaConf.select(config, "training.lam", default=1.0))
    mode = _analysis_mode(config)
    metric_modes = _parse_metric_modes(OmegaConf.select(config, "analysis.metric_modes", default=None))
    output_prefix = _output_prefix(config)

    primary_input_path = _primary_input_path(config)
    if not primary_input_path.exists():
        raise FileNotFoundError(f"Primary analysis input not found: {primary_input_path}")

    primary_samples, primary_metadata = _load_samples(primary_input_path, gamma=gamma)
    primary_metadata.update(
        {
            "mode": mode,
            "metric_modes": metric_modes,
            "gamma": gamma,
            "lam": lam,
            "project": config.experiment.project,
        }
    )

    records = _collect_records(primary_samples, metric_modes=metric_modes, gamma=gamma, lam=lam)

    output_dir = Path(config.experiment.project) / "temp_data"
    if mode in {"both", "same_sample"}:
        detail_path = output_dir / f"{output_prefix}.jsonl"
        summary_path = output_dir / f"{output_prefix}-summary.json"
        step_text_path = _step_text_output_path(config, output_prefix)
        _write_jsonl(detail_path, records)
        _write_json(
            summary_path,
            _build_same_sample_summary(
                primary_samples,
                records,
                primary_metadata,
                metric_modes=metric_modes,
            ),
        )
        if bool(OmegaConf.select(config, "analysis.save_step_text_json", default=True)):
            _write_json(
                step_text_path,
                _build_step_text_payload(
                    samples=primary_samples,
                    config=config,
                    metric_modes=metric_modes,
                    gamma=gamma,
                    lam=lam,
                ),
            )
        print(f"Wrote detail records to {detail_path}")
        print(f"Wrote same-sample summary to {summary_path}")
        if bool(OmegaConf.select(config, "analysis.save_step_text_json", default=True)):
            print(f"Wrote step text analysis to {step_text_path}")

    if mode in {"both", "cross_run"}:
        cross_path = output_dir / f"{output_prefix}-cross_run.json"
        try:
            compare_input_path = _compare_input_path(config)
        except ValueError as exc:
            if mode == "cross_run":
                raise
            _write_cross_run_skip(cross_path, primary_metadata, str(exc))
            print(f"Skipped cross-run summary: {exc}")
            return

        if not compare_input_path.exists():
            message = f"Compare analysis input not found: {compare_input_path}"
            if mode == "cross_run":
                raise FileNotFoundError(message)
            _write_cross_run_skip(cross_path, primary_metadata, message)
            print(f"Skipped cross-run summary: {message}")
            return

        compare_samples, compare_metadata = _load_samples(compare_input_path, gamma=gamma)
        compare_metadata.update(
            {
                "metric_modes": metric_modes,
                "gamma": gamma,
                "lam": lam,
            }
        )
        compare_records = _collect_records(compare_samples, metric_modes=metric_modes, gamma=gamma, lam=lam)
        _write_json(
            cross_path,
            _build_cross_run_summary(
                primary_samples,
                records,
                primary_metadata,
                compare_samples,
                compare_records,
                compare_metadata,
                metric_modes=metric_modes,
            ),
        )
        print(f"Wrote cross-run summary to {cross_path}")


if __name__ == "__main__":
    main()
