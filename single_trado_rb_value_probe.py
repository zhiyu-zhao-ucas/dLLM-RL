import argparse
import asyncio
import concurrent.futures
import html
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
_CACHE_ROOT = "/dev/shm/torch_cache"
os.makedirs(_CACHE_ROOT, exist_ok=True)
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(_CACHE_ROOT, "torch_extensions"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(_CACHE_ROOT, "triton"))
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("XDG_CACHE_HOME", _CACHE_ROOT)
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.pop("NCCL_BLOCKING_WAIT", None)
os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)


REPO_ROOT = Path(__file__).resolve().parent
SAMPLE_ROOT = REPO_ROOT / "sample"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(SAMPLE_ROOT))


TRADO_MASK_TOKEN_ID = 151669
DEFAULT_QUESTION = "Solve for x: 2x + 3 = 11. Put the final answer in \\boxed{}."
DEFAULT_ANSWER = "4"
EPS = 1e-8


@dataclass
class SampleView:
    sample_index: int
    sample_name: str
    sampling_round: int
    task_id: str
    prompt: str
    response: str
    extracted_answer: str
    raw_reward: float
    reward: float
    correctness: Optional[bool]
    step_map: List[int]
    response_token_ids: List[int]
    response_length: int
    token_rewards: List[float]
    step_ranks: List[int]
    step_to_rank: Dict[int, int]
    positions_by_rank: Dict[int, List[int]]
    step_rewards: List[float]
    plain_returns: List[float]
    rb_returns: List[float]
    rb_branch: Optional[Dict[str, Any]] = None
    is_main_branch: bool = False
    branch_prob: float = 1.0
    expansion_pos: Optional[int] = None
    expansion_rank: Optional[int] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a single TraDo RB rollout, compare token-level plain vs RB-aware value estimates for the same sample, and save JSON + visualization."
    )
    parser.add_argument("--config", type=str, default="configs/rl_trado_with_value.yaml")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--answer", type=str, default=None)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--budget", type=int, default=4, help="Total sampled responses including the main branch.")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--denoising-steps-per-block", type=int, default=None)
    parser.add_argument("--dynamic-threshold", type=float, default=None)
    parser.add_argument("--start-with-think", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-active", type=int, default=None)
    parser.add_argument("--rb-top-k", type=int, default=None)
    parser.add_argument("--rb-max-expansion-points", type=int, default=32)
    parser.add_argument("--max-report-samples", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", type=str, default="artifacts/single_trado_rb_value_probe")
    return parser.parse_args()


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def nested_get(config: Dict[str, Any], path: str, default: Any = None) -> Any:
    node: Any = config
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def pick_value(cli_value: Any, config: Dict[str, Any], path: str, default: Any) -> Any:
    if cli_value is not None:
        return cli_value
    return nested_get(config, path, default)


def extract_final_boxed_answer(text: str) -> str:
    tag = r"\boxed{"
    start = text.rfind(tag)
    if start < 0:
        return "Can not extract the answer!"

    idx = start + len(tag)
    depth = 1
    buffer: List[str] = []
    while idx < len(text) and depth:
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        buffer.append(ch)
        idx += 1
    return "".join(buffer) if depth == 0 else "Can not extract the answer!"


def normalize_answer_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    stripped = str(text).strip()
    if not stripped:
        return ""
    stripped = stripped.replace("$", "")
    stripped = stripped.replace("\\boxed{", "")
    stripped = stripped.replace("}", "")
    stripped = re.sub(r"\s+", "", stripped)
    return stripped


def compare_answers(predicted: str, gold: Optional[str]) -> Optional[bool]:
    if gold is None:
        return None

    try:
        from reward.math_utils import is_equiv

        if is_equiv(predicted, gold):
            return True
    except Exception:
        pass

    return normalize_answer_text(predicted) == normalize_answer_text(gold)


def compute_correctness_with_reward_pipeline(
    extracted_outputs: List[str],
    ground_truth_answer: Optional[str],
) -> List[Optional[bool]]:
    if ground_truth_answer is None:
        return [None] * len(extracted_outputs)

    try:
        import reward.math_utils as math_utils

        async def get_correctness() -> List[bool]:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=64)
            tasks = [
                math_utils.is_equal(predicted, ground_truth_answer, executor)
                for predicted in extracted_outputs
            ]
            try:
                return [bool(x) for x in await asyncio.gather(*tasks)]
            finally:
                executor.shutdown(wait=True, cancel_futures=False)

        return list(asyncio.run(get_correctness()))
    except Exception:
        return [compare_answers(predicted, ground_truth_answer) for predicted in extracted_outputs]


def z_score_normalize(values: List[float]) -> List[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    std = variance ** 0.5
    if std == 0:
        return [0.0 for _ in values]
    return [float((x - mean) / std) for x in values]


def build_prompt(question: str, start_with_think: bool) -> str:
    if start_with_think:
        return (
            "<|im_start|>user\n"
            "You need to put your final answer in \\boxed{}. This is the problem:\n"
            f"{question}\n<|im_end|>\n"
            "<|im_start|>assistant<think>\n"
        )
    return (
        "<|im_start|>user\n"
        f"{question}\n"
        "Please reason step by step, and put your final answer within \\boxed{}.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def select_question_and_answer(args: argparse.Namespace) -> Dict[str, Any]:
    if args.question is not None:
        return {
            "question": args.question,
            "answer": args.answer,
            "source": "--question",
        }

    if args.data:
        data_path = Path(args.data)
        with data_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if args.sample_index < 0 or args.sample_index >= len(data):
            raise IndexError(f"sample_index={args.sample_index} is out of range for {data_path}.")
        item = data[args.sample_index]
        question = item.get("question") or item.get("problem") or DEFAULT_QUESTION
        answer = (
            args.answer
            or item.get("ground_truth_answer")
            or item.get("answer")
            or item.get("final_answer")
            or item.get("target")
        )
        if answer is None and isinstance(item.get("solution"), str):
            extracted = extract_final_boxed_answer(item["solution"])
            answer = None if extracted == "Can not extract the answer!" else extracted
        return {
            "question": question,
            "answer": answer,
            "source": f"{data_path}[{args.sample_index}]",
        }

    return {
        "question": DEFAULT_QUESTION,
        "answer": args.answer or DEFAULT_ANSWER,
        "source": "built-in-default",
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def build_sampling_params(
    config: Dict[str, Any],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    block_size: int,
    denoising_steps_per_block: int,
    dynamic_threshold: float,
    collect_rb_candidates: bool,
    rb_top_k: int,
):
    from jetengine_ext.sampling_params import SamplingParams

    return SamplingParams(
        temperature=float(temperature),
        topk=int(top_k),
        topp=float(top_p),
        max_tokens=int(max_new_tokens),
        collect_rb_candidates=bool(collect_rb_candidates),
        rb_top_k=int(rb_top_k) if collect_rb_candidates else 0,
        remasking_strategy=str(nested_get(config, "rollout.remasking_strategy", "low_confidence_static")),
        block_length=int(block_size),
        denoising_steps=int(denoising_steps_per_block),
        dynamic_threshold=float(dynamic_threshold),
    )


def build_llm(model_name: str, tensor_parallel_size: int, block_size: int, gpu_memory_utilization: float):
    from jetengine_ext.llm import LLM

    return LLM(
        model_name,
        enforce_eager=(int(tensor_parallel_size) == 1),
        tensor_parallel_size=int(tensor_parallel_size),
        mask_token_id=TRADO_MASK_TOKEN_ID,
        block_length=int(block_size),
        gpu_memory_utilization=float(gpu_memory_utilization),
    )


def safe_llm_exit(llm: Any) -> None:
    if llm is None:
        return
    try:
        llm.exit()
    except Exception:
        pass


def run_generation(
    prompts_or_requests: List[Any],
    *,
    model_name: str,
    tensor_parallel_size: int,
    block_size: int,
    gpu_memory_utilization: float,
    sampling_params: Any,
    max_active: int,
) -> List[Dict[str, Any]]:
    llm = None
    try:
        llm = build_llm(
            model_name=model_name,
            tensor_parallel_size=tensor_parallel_size,
            block_size=block_size,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        return llm.generate_streaming(
            prompts_or_requests,
            sampling_params,
            max_active=int(max_active),
            use_tqdm=False,
        )
    finally:
        safe_llm_exit(llm)


def normalize_rb_candidate(candidate: Optional[Dict[str, Any]]) -> Optional[Tuple[List[int], List[float]]]:
    if not candidate:
        return None
    token_ids = candidate.get("token_ids") or []
    probs = candidate.get("probs") or []
    usable = min(len(token_ids), len(probs))
    if usable <= 0:
        return None
    return [int(x) for x in token_ids[:usable]], [float(x) for x in probs[:usable]]


def get_candidate_snapshot(candidate: Dict[str, Any], snapshots: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
    if not candidate:
        return None, None
    snapshot_id = candidate.get("snapshot_id")
    local_idx = candidate.get("local_idx")
    if snapshot_id is None or local_idx is None:
        return None, None
    if int(snapshot_id) < 0 or int(snapshot_id) >= len(snapshots):
        return None, None
    return snapshots[int(snapshot_id)], int(local_idx)


def sanitize_token_for_display(token_text: str) -> str:
    if token_text == "":
        return "<empty>"
    token_text = token_text.replace("\n", "\\n")
    token_text = token_text.replace("\t", "\\t")
    if token_text.strip() == "":
        return "<sp>" if " " in token_text else token_text
    return token_text


def normalize_step_map(step_map: List[Any], token_count: int) -> List[int]:
    normalized: List[int] = []
    for idx, value in enumerate(step_map[:token_count]):
        try:
            normalized.append(int(value))
        except Exception:
            normalized.append(idx)

    if not normalized and token_count > 0:
        return list(range(token_count))

    while len(normalized) < token_count:
        next_step = normalized[-1] + 1 if normalized else len(normalized)
        normalized.append(next_step)
    return normalized


def build_step_index(step_map: List[int]) -> Tuple[List[int], Dict[int, int], Dict[int, List[int]]]:
    uniq_steps = sorted(set(step_map))
    step_to_rank = {step_id: rank for rank, step_id in enumerate(uniq_steps)}
    positions_by_rank: Dict[int, List[int]] = defaultdict(list)
    for pos, step_id in enumerate(step_map):
        positions_by_rank[step_to_rank[step_id]].append(pos)
    return uniq_steps, step_to_rank, dict(positions_by_rank)


def compute_returns(step_rewards: List[float], gamma: float) -> List[float]:
    returns = [0.0] * len(step_rewards)
    running = 0.0
    for idx in range(len(step_rewards) - 1, -1, -1):
        running = float(step_rewards[idx]) + float(gamma) * running
        returns[idx] = float(running)
    return returns


def compute_step_values(returns: List[float], gamma: float) -> List[float]:
    values = [0.0] * len(returns)
    for idx in range(len(returns)):
        values[idx] = float(gamma * returns[idx + 1]) if idx + 1 < len(returns) else 0.0
    return values


def compute_step_advantages(returns: List[float], values: List[float]) -> List[float]:
    return [float(ret - val) for ret, val in zip(returns, values)]


def build_token_rewards(step_map: List[int], reward: float) -> List[float]:
    if not step_map:
        return []
    last_step = max(step_map)
    token_rewards = [0.0] * len(step_map)
    last_positions = [idx for idx, step_id in enumerate(step_map) if step_id == last_step]
    for pos in last_positions:
        token_rewards[pos] = float(reward)
    return token_rewards


def build_step_rewards(positions_by_rank: Dict[int, List[int]], token_rewards: List[float]) -> List[float]:
    step_rewards = [0.0] * len(positions_by_rank)
    for rank, positions in positions_by_rank.items():
        vals = [token_rewards[pos] for pos in positions if pos < len(token_rewards)]
        step_rewards[rank] = float(sum(vals) / max(1, len(vals)))
    return step_rewards


def build_sample(
    *,
    sample_index: int,
    sample_name: str,
    sampling_round: int,
    task_id: str,
    prompt: str,
    output_item: Dict[str, Any],
    gold_answer: Optional[str],
    rb_branch: Optional[Dict[str, Any]],
    gamma: float,
) -> SampleView:
    response = str(output_item["text"])
    response_token_ids = [int(x) for x in output_item.get("token_ids") or []]
    step_map = normalize_step_map(output_item.get("first_unmask_times") or [], len(response_token_ids))
    extracted_answer = extract_final_boxed_answer(response)

    step_ranks, step_to_rank, positions_by_rank = build_step_index(step_map)
    token_rewards = build_token_rewards(step_map, reward=0.0)
    step_rewards = build_step_rewards(positions_by_rank, token_rewards)
    plain_returns = compute_returns(step_rewards, gamma=gamma)

    sample = SampleView(
        sample_index=sample_index,
        sample_name=sample_name,
        sampling_round=sampling_round,
        task_id=task_id,
        prompt=prompt,
        response=response,
        extracted_answer=extracted_answer,
        raw_reward=0.0,
        reward=0.0,
        correctness=compare_answers(extracted_answer, gold_answer),
        step_map=step_map,
        response_token_ids=response_token_ids,
        response_length=len(response_token_ids),
        token_rewards=token_rewards,
        step_ranks=step_ranks,
        step_to_rank=step_to_rank,
        positions_by_rank=positions_by_rank,
        step_rewards=step_rewards,
        plain_returns=plain_returns,
        rb_returns=list(plain_returns),
        rb_branch=rb_branch,
        is_main_branch=bool(rb_branch.get("is_main_branch", False)) if isinstance(rb_branch, dict) else False,
        branch_prob=float(rb_branch.get("branch_prob", 1.0)) if isinstance(rb_branch, dict) else 1.0,
    )

    if isinstance(rb_branch, dict):
        expansion_pos = rb_branch.get("t", rb_branch.get("expansion_t"))
        try:
            expansion_pos = int(expansion_pos) if expansion_pos is not None else None
        except Exception:
            expansion_pos = None
        if expansion_pos is not None and 0 <= expansion_pos < len(step_map):
            sample.expansion_pos = expansion_pos
            sample.expansion_rank = sample.step_to_rank.get(step_map[expansion_pos])

    return sample


def apply_reward_pipeline(samples: List[SampleView], config: Dict[str, Any], ground_truth_answer: Optional[str], gamma: float) -> Dict[str, Any]:
    extracted_outputs = [sample.extracted_answer for sample in samples]
    correctness_list = compute_correctness_with_reward_pipeline(extracted_outputs, ground_truth_answer)

    rollout_max_gen_length = nested_get(config, "rollout.max_gen_length", None)
    rollout_max_token = nested_get(config, "rollout.max_token", None)

    final_correctness: List[bool] = []
    for idx, sample in enumerate(samples):
        correctness = bool(correctness_list[idx]) if correctness_list[idx] is not None else False
        if rollout_max_gen_length is not None and sample.response_length >= int(rollout_max_gen_length) - 5:
            correctness = False
        if rollout_max_token is not None and sample.response_length >= int(rollout_max_token) - 5:
            correctness = False
        final_correctness.append(correctness)

    raw_rewards = [1.0 if correctness else 0.0 for correctness in final_correctness]
    zscore_rewards = z_score_normalize(raw_rewards)
    proportion = (sum(raw_rewards) / len(raw_rewards)) if raw_rewards else 0.0
    would_be_kept_for_train = not (proportion > 0.8 or proportion < 0.2)

    for sample, correctness, raw_reward, reward_zscore in zip(samples, final_correctness, raw_rewards, zscore_rewards):
        sample.correctness = correctness
        sample.raw_reward = float(raw_reward)
        sample.reward = float(reward_zscore)
        sample.token_rewards = build_token_rewards(sample.step_map, reward=sample.reward)
        sample.step_rewards = build_step_rewards(sample.positions_by_rank, sample.token_rewards)
        sample.plain_returns = compute_returns(sample.step_rewards, gamma=gamma)
        sample.rb_returns = list(sample.plain_returns)

    return {
        "num_samples": len(samples),
        "num_correct": int(sum(raw_rewards)),
        "proportion_correct": float(proportion),
        "would_be_kept_for_train": bool(would_be_kept_for_train),
        "raw_rewards": [float(x) for x in raw_rewards],
        "zscore_rewards": [float(x) for x in zscore_rewards],
        "rollout_max_gen_length": None if rollout_max_gen_length is None else int(rollout_max_gen_length),
        "rollout_max_token": None if rollout_max_token is None else int(rollout_max_token),
    }


def is_duplicate_fallback(sample: SampleView) -> bool:
    if not isinstance(sample.rb_branch, dict):
        return False
    return sample.rb_branch.get("branch_mode") == "duplicate_fallback"


def get_frozen_positions(sample: SampleView) -> set[int]:
    frozen: set[int] = set()
    if not isinstance(sample.rb_branch, dict):
        return frozen
    raw_positions = sample.rb_branch.get("frozen_response_positions") or []
    for pos in raw_positions:
        try:
            pos_int = int(pos)
        except Exception:
            continue
        if pos_int >= 0:
            frozen.add(pos_int)
    return frozen


def shared_prefix_length(lhs: List[int], rhs: List[int]) -> int:
    limit = min(len(lhs), len(rhs))
    idx = 0
    while idx < limit and lhs[idx] == rhs[idx]:
        idx += 1
    return idx


def build_prefix_match_cache(samples: List[SampleView]) -> Dict[Tuple[int, int], int]:
    cache: Dict[Tuple[int, int], int] = {}
    for lhs in samples:
        for rhs in samples:
            key = (lhs.sample_index, rhs.sample_index)
            if key in cache:
                continue
            lcp = shared_prefix_length(lhs.response_token_ids, rhs.response_token_ids)
            cache[(lhs.sample_index, rhs.sample_index)] = lcp
            cache[(rhs.sample_index, lhs.sample_index)] = lcp
    return cache


def sample_weight(sample: SampleView, rb_aware: bool) -> float:
    if not rb_aware:
        return 1.0
    if sample.is_main_branch:
        return 1.0
    return max(EPS, float(sample.branch_prob))


def estimate_token_values_for_sample(
    sample: SampleView,
    all_samples: List[SampleView],
    prefix_match_cache: Dict[Tuple[int, int], int],
    *,
    rb_aware: bool,
) -> List[float]:
    values: List[float] = []
    for pos in range(len(sample.response_token_ids)):
        matched = [
            other
            for other in all_samples
            if prefix_match_cache.get((sample.sample_index, other.sample_index), 0) > pos
        ]
        if not matched:
            values.append(float(sample.reward))
            continue

        weighted_sum = 0.0
        total_weight = 0.0
        for other in matched:
            weight = sample_weight(other, rb_aware=rb_aware)
            weighted_sum += weight * float(other.reward)
            total_weight += weight
        if total_weight <= 0:
            values.append(float(sample.reward))
        else:
            values.append(float(weighted_sum / total_weight))
    return values


def mean_by_positions(values: List[float], positions: List[int]) -> float:
    if not positions:
        return 0.0
    return float(sum(values[pos] for pos in positions if pos < len(values)) / max(1, len(positions)))


def compute_step_advantages_from_value_means(
    step_rewards: List[float],
    step_value_means: List[float],
    gamma: float,
    lam: float,
) -> List[float]:
    step_advantages = [0.0] * len(step_rewards)
    running = 0.0
    for idx in range(len(step_rewards) - 1, -1, -1):
        next_value = step_value_means[idx + 1] if idx + 1 < len(step_value_means) else 0.0
        delta = float(step_rewards[idx] - step_value_means[idx] + gamma * next_value)
        running = delta + gamma * lam * running
        step_advantages[idx] = float(running)
    return step_advantages


def compute_token_metrics_for_sample(
    sample: SampleView,
    *,
    token_values: List[float],
    step_returns: List[float],
    gamma: float,
    lam: float,
) -> Dict[str, List[float]]:
    step_value_means = [
        mean_by_positions(token_values, sample.positions_by_rank.get(rank, []))
        for rank in range(len(sample.step_ranks))
    ]
    step_advantages = compute_step_advantages_from_value_means(
        sample.step_rewards,
        step_value_means,
        gamma=gamma,
        lam=lam,
    )

    token_returns: List[float] = []
    token_advantages: List[float] = []
    inactive_positions = get_frozen_positions(sample)
    if not sample.is_main_branch and sample.expansion_pos is not None:
        inactive_positions.update(range(max(0, int(sample.expansion_pos))))

    for pos in range(len(sample.response_token_ids)):
        step_id = sample.step_map[pos] if pos < len(sample.step_map) else pos
        step_rank = sample.step_to_rank.get(step_id, pos)
        rj = sample.token_rewards[pos] if pos < len(sample.token_rewards) else 0.0
        r_next = step_returns[step_rank + 1] if step_rank + 1 < len(step_returns) else 0.0
        v_next = step_value_means[step_rank + 1] if step_rank + 1 < len(step_value_means) else 0.0
        a_next = step_advantages[step_rank + 1] if step_rank + 1 < len(step_advantages) else 0.0

        token_return = float(rj + gamma * r_next)
        token_advantage = float((rj - token_values[pos]) + gamma * v_next + gamma * lam * a_next)

        if pos in inactive_positions:
            token_advantage = 0.0
            token_return = float(token_values[pos])

        token_returns.append(token_return)
        token_advantages.append(token_advantage)

    return {
        "token_values": [float(x) for x in token_values],
        "step_value_means": [float(x) for x in step_value_means],
        "token_returns": token_returns,
        "token_advantages": token_advantages,
        "step_advantages": [float(x) for x in step_advantages],
    }


def build_token_metrics_by_sample(
    samples: List[SampleView],
    *,
    gamma: float,
    lam: float,
) -> Dict[int, Dict[str, Any]]:
    prefix_match_cache = build_prefix_match_cache(samples)
    metrics: Dict[int, Dict[str, Any]] = {}

    for sample in samples:
        plain_token_values = estimate_token_values_for_sample(
            sample,
            samples,
            prefix_match_cache,
            rb_aware=False,
        )
        rb_token_values = estimate_token_values_for_sample(
            sample,
            samples,
            prefix_match_cache,
            rb_aware=True,
        )
        plain_metrics = compute_token_metrics_for_sample(
            sample,
            token_values=plain_token_values,
            step_returns=sample.plain_returns,
            gamma=gamma,
            lam=lam,
        )
        rb_metrics = compute_token_metrics_for_sample(
            sample,
            token_values=rb_token_values,
            step_returns=sample.rb_returns,
            gamma=gamma,
            lam=lam,
        )
        metrics[sample.sample_index] = {
            "plain_token_values": plain_metrics["token_values"],
            "rb_token_values": rb_metrics["token_values"],
            "plain_token_returns": plain_metrics["token_returns"],
            "rb_token_returns": rb_metrics["token_returns"],
            "plain_token_advantages": plain_metrics["token_advantages"],
            "rb_token_advantages": rb_metrics["token_advantages"],
            "plain_step_values": plain_metrics["step_value_means"],
            "rb_step_values": rb_metrics["step_value_means"],
            "plain_step_advantages": plain_metrics["step_advantages"],
            "rb_step_advantages": rb_metrics["step_advantages"],
        }
    return metrics


def detect_uniform_series(values: List[float], atol: float = 1e-8) -> bool:
    if len(values) <= 1:
        return True
    base = float(values[0])
    return all(abs(float(x) - base) <= atol for x in values[1:])


def identify_value_drop_positions(
    sample: SampleView,
    token_values: List[float],
    *,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    drops: List[Dict[str, Any]] = []
    for pos in range(len(token_values) - 1):
        before = float(token_values[pos])
        after = float(token_values[pos + 1])
        drop = before - after
        if drop <= 0:
            continue
        drops.append(
            {
                "from_pos": int(pos),
                "to_pos": int(pos + 1),
                "step_id": int(sample.step_map[pos]) if pos < len(sample.step_map) else int(pos),
                "drop": float(drop),
                "before_value": before,
                "after_value": after,
            }
        )
    drops.sort(key=lambda item: (-item["drop"], item["from_pos"]))
    return drops[:top_k]


def compute_rb_returns_for_group(group: List[SampleView], gamma: float) -> Dict[str, Any]:
    for sample in group:
        sample.rb_returns = list(sample.plain_returns)

    if not group:
        return {"main_sample_index": None, "num_side_branches": 0}

    main_sample = next((sample for sample in group if sample.is_main_branch), group[0])
    main_sample.is_main_branch = True

    if len(group) <= 1:
        return {
            "main_sample_index": main_sample.sample_index,
            "num_side_branches": 0,
            "expansion_probs": {},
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

        prob = max(0.0, float(sample.branch_prob))
        if prob <= 0.0:
            continue

        branch_return = sample.plain_returns[branch_rank]
        expansion_returns[main_rank] += prob * branch_return
        expansion_probs[main_rank] += prob

    if not expansion_returns:
        return {
            "main_sample_index": main_sample.sample_index,
            "num_side_branches": max(0, len(group) - 1),
            "expansion_probs": {},
        }

    main_rb_returns = [0.0] * len(main_sample.step_rewards)
    for rank in range(len(main_sample.step_rewards) - 1, -1, -1):
        next_plain = main_rb_returns[rank + 1] if rank + 1 < len(main_rb_returns) else 0.0
        if (rank + 1) in expansion_returns:
            side_mass = expansion_probs[rank + 1]
            residual = max(0.0, 1.0 - side_mass)
            expected_next = expansion_returns[rank + 1] + residual * next_plain
        else:
            expected_next = next_plain
        main_rb_returns[rank] = main_sample.step_rewards[rank] + gamma * expected_next

    main_sample.rb_returns = [float(x) for x in main_rb_returns]
    return {
        "main_sample_index": main_sample.sample_index,
        "num_side_branches": max(0, len(group) - 1),
        "expansion_probs": {str(k): float(v) for k, v in expansion_probs.items()},
    }


def compute_rb_returns_across_rounds(samples: List[SampleView], gamma: float) -> Dict[str, Any]:
    by_round: Dict[int, List[SampleView]] = defaultdict(list)
    for sample in samples:
        by_round[sample.sampling_round].append(sample)

    round_summaries: Dict[str, Any] = {}
    total_side_branches = 0
    for round_index, group in sorted(by_round.items()):
        summary = compute_rb_returns_for_group(group, gamma=gamma)
        round_summaries[str(round_index)] = summary
        total_side_branches += int(summary.get("num_side_branches", 0))

    return {
        "num_rounds": len(by_round),
        "total_side_branches": total_side_branches,
        "round_summaries": round_summaries,
    }


def token_is_active(sample: SampleView, token_pos: int) -> bool:
    if sample.is_main_branch or sample.expansion_pos is None:
        return True
    return token_pos >= sample.expansion_pos


def decode_tokens_for_sample(sample: SampleView, tokenizer: Any) -> List[str]:
    decoded = []
    for token_id in sample.response_token_ids:
        try:
            token_text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
        except Exception:
            token_text = f"<tok:{token_id}>"
        decoded.append(token_text)
    return decoded


def load_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception:
        llm = None
        try:
            llm = build_llm(
                model_name=model_name,
                tensor_parallel_size=1,
                block_size=4,
                gpu_memory_utilization=0.01,
            )
            return llm.tokenizer
        finally:
            safe_llm_exit(llm)


def build_token_records(sample: SampleView, tokenizer: Any, token_metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    decoded_tokens = decode_tokens_for_sample(sample, tokenizer)
    records: List[Dict[str, Any]] = []

    for pos, token_id in enumerate(sample.response_token_ids):
        step_id = sample.step_map[pos] if pos < len(sample.step_map) else pos
        step_rank = sample.step_to_rank.get(step_id, pos)
        plain_return = token_metrics["plain_token_returns"][pos] if pos < len(token_metrics["plain_token_returns"]) else 0.0
        plain_value = token_metrics["plain_token_values"][pos] if pos < len(token_metrics["plain_token_values"]) else 0.0
        plain_advantage = token_metrics["plain_token_advantages"][pos] if pos < len(token_metrics["plain_token_advantages"]) else 0.0
        rb_return = token_metrics["rb_token_returns"][pos] if pos < len(token_metrics["rb_token_returns"]) else 0.0
        rb_value = token_metrics["rb_token_values"][pos] if pos < len(token_metrics["rb_token_values"]) else 0.0
        rb_advantage = token_metrics["rb_token_advantages"][pos] if pos < len(token_metrics["rb_token_advantages"]) else 0.0
        rb_active = token_is_active(sample, pos)

        records.append(
            {
                "sample_index": sample.sample_index,
                "sample_name": sample.sample_name,
                "token_pos": pos,
                "token_id": int(token_id),
                "token_text": decoded_tokens[pos] if pos < len(decoded_tokens) else "",
                "display_token": sanitize_token_for_display(decoded_tokens[pos] if pos < len(decoded_tokens) else ""),
                "step_id": int(step_id),
                "step_rank": int(step_rank),
                "raw_reward": float(sample.raw_reward),
                "reward_zscore": float(sample.reward),
                "reward": float(sample.token_rewards[pos]) if pos < len(sample.token_rewards) else 0.0,
                "plain_q_value": float(plain_return),
                "plain_return": float(plain_return),
                "plain_value": float(plain_value),
                "plain_advantage": float(plain_advantage),
                "rb_q_value": float(rb_return),
                "rb_return": float(rb_return),
                "rb_value": float(rb_value),
                "rb_advantage": float(rb_advantage),
                "delta_return": float(rb_return - plain_return),
                "delta_value": float(rb_value - plain_value),
                "delta_advantage": float(rb_advantage - plain_advantage),
                "rb_active_for_training": bool(rb_active),
                "rb_return_for_training": float(rb_return if rb_active else rb_value),
                "is_main_branch": bool(sample.is_main_branch),
                "branch_prob": float(sample.branch_prob),
            }
        )
    return records


def create_branch_requests(
    *,
    main_output: Dict[str, Any],
    budget: int,
    rb_dynamic_threshold: float,
    rb_max_expansion_points: int,
    event_prefix: str = "",
):
    from jetengine_ext.engine.sequence import ReplayBranchRequest

    token_ids = list(main_output.get("token_ids") or [])
    step_map = normalize_step_map(main_output.get("first_unmask_times") or [], len(token_ids))
    candidates = list(main_output.get("rb_candidates") or [])
    snapshots = list(main_output.get("rb_snapshots") or [])
    usable = min(len(token_ids), len(step_map), len(candidates))

    if budget <= 1 or usable <= 0 or not snapshots:
        return [], [], []

    points = []
    for token_pos in range(usable):
        candidate = candidates[token_pos]
        candidate_info = normalize_rb_candidate(candidate)
        if candidate_info is None:
            continue
        snapshot, local_idx = get_candidate_snapshot(candidate, snapshots)
        if snapshot is None:
            continue

        top_ids, top_probs = candidate_info
        actual_tok = int(token_ids[token_pos])
        alt_candidates = [
            (int(tok_id), float(tok_prob))
            for tok_id, tok_prob in zip(top_ids, top_probs)
            if int(tok_id) != actual_tok
        ]
        if not alt_candidates:
            continue

        uncertainty = 1.0 - float(top_probs[0])
        if uncertainty < (1.0 - float(rb_dynamic_threshold)):
            continue

        actual_prob = None
        for tok_id, tok_prob in zip(top_ids, top_probs):
            if int(tok_id) == actual_tok:
                actual_prob = float(tok_prob)
                break

        points.append(
            {
                "uncertainty": float(uncertainty),
                "expansion_step": int(step_map[token_pos]),
                "token_pos": int(token_pos),
                "snapshot_id": int(candidate.get("snapshot_id")),
                "local_idx": int(local_idx),
                "snapshot": snapshot,
                "actual_token_id": actual_tok,
                "actual_token_prob": actual_prob,
                "candidate_token_ids": [int(x) for x in top_ids],
                "candidate_probs": [float(x) for x in top_probs],
                "alt_candidates": alt_candidates,
            }
        )

    points.sort(key=lambda item: (-item["uncertainty"], item["expansion_step"], item["token_pos"]))
    if rb_max_expansion_points > 0:
        points = points[:rb_max_expansion_points]

    remaining = budget - 1
    branch_requests = []
    branch_metas = []
    branch_events = []

    for point in points:
        if remaining <= 0:
            break
        snapshot = point["snapshot"]
        block_response_positions = list(snapshot.get("block_response_positions") or [])
        if point["local_idx"] < 0 or point["local_idx"] >= len(block_response_positions):
            continue
        if int(block_response_positions[point["local_idx"]]) != point["token_pos"]:
            continue

        frozen_positions = sorted(
            {
                int(pos)
                for pos in (snapshot.get("frozen_response_positions") or [])
                if hasattr(pos, "__int__") and int(pos) >= 0 and int(pos) != point["token_pos"]
            }
        )

        selected_alts = []
        for candidate_rank, (alt_tok_id, alt_prob) in enumerate(point["alt_candidates"], start=1):
            if remaining <= 0:
                break

            event_id = f"{event_prefix}pos{point['token_pos']}_alt{int(alt_tok_id)}"
            branch_meta = {
                "event_id": event_id,
                "branch_prob": float(alt_prob),
                "is_main_branch": False,
                "branch_mode": "post_step_replay",
                "t": int(point["token_pos"]),
                "expansion_step": int(point["expansion_step"]),
                "actual_token_id": int(point["actual_token_id"]),
                "actual_token_prob": point["actual_token_prob"],
                "alt_token_id": int(alt_tok_id),
                "alt_token_rank": int(candidate_rank),
                "snapshot_id": int(point["snapshot_id"]),
                "frozen_response_positions": frozen_positions,
                "selection_uncertainty": float(point["uncertainty"]),
            }
            branch_requests.append(
                ReplayBranchRequest(
                    prefix_token_ids=list(snapshot.get("prefix_token_ids") or []),
                    num_prompt_tokens=int(snapshot.get("num_prompt_tokens", 0)),
                    prefix_first_unmask_steps=list(snapshot.get("prefix_first_unmask_steps") or []),
                    intermediate_block_tokens=list(snapshot.get("intermediate_block_tokens") or []),
                    block_first_unmask_steps=(
                        list(snapshot["block_first_unmask_steps"])
                        if snapshot.get("block_first_unmask_steps") is not None
                        else None
                    ),
                    current_denoising_step=int(snapshot.get("current_denoising_step", 0)),
                    global_denoising_step=int(snapshot.get("global_denoising_step", 0)),
                    status_after_step=snapshot.get("status_after_step", "DENOISING"),
                    target_local_idx=int(point["local_idx"]),
                    alt_tok_id=int(alt_tok_id),
                    frozen_response_positions=frozen_positions,
                    branch_meta=branch_meta,
                )
            )
            branch_metas.append(branch_meta)
            selected_alts.append(
                {
                    "event_id": event_id,
                    "alt_token_id": int(alt_tok_id),
                    "alt_prob": float(alt_prob),
                    "candidate_rank": int(candidate_rank),
                }
            )
            remaining -= 1

        branch_events.append(
            {
                "token_pos": int(point["token_pos"]),
                "expansion_step": int(point["expansion_step"]),
                "uncertainty": float(point["uncertainty"]),
                "actual_token_id": int(point["actual_token_id"]),
                "actual_token_prob": point["actual_token_prob"],
                "candidate_token_ids": point["candidate_token_ids"],
                "candidate_probs": point["candidate_probs"],
                "selected_branches": selected_alts,
            }
        )

    return branch_requests, branch_metas, branch_events


def summarize_samples(samples: List[SampleView], tokenizer: Any, token_metrics_by_sample: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary = []
    for sample in samples:
        token_metrics = token_metrics_by_sample[sample.sample_index]
        summary.append(
            {
                "sample_index": sample.sample_index,
                "sample_name": sample.sample_name,
                "sampling_round": sample.sampling_round,
                "is_main_branch": sample.is_main_branch,
                "branch_prob": float(sample.branch_prob),
                "raw_reward": float(sample.raw_reward),
                "reward_zscore": float(sample.reward),
                "correctness": sample.correctness,
                "response": sample.response,
                "full_output": sample.response,
                "response_length": int(sample.response_length),
                "extracted_output": sample.extracted_answer,
                "step_count": len(sample.step_ranks),
                "plain_returns": [float(x) for x in sample.plain_returns],
                "plain_q_values": [float(x) for x in token_metrics["plain_token_returns"]],
                "plain_values": [float(x) for x in token_metrics["plain_token_values"]],
                "plain_advantages": [float(x) for x in token_metrics["plain_token_advantages"]],
                "rb_returns": [float(x) for x in sample.rb_returns],
                "rb_q_values": [float(x) for x in token_metrics["rb_token_returns"]],
                "rb_values": [float(x) for x in token_metrics["rb_token_values"]],
                "rb_advantages": [float(x) for x in token_metrics["rb_token_advantages"]],
                "rb_branch": sample.rb_branch,
                "response_token_ids": [int(x) for x in sample.response_token_ids],
                "step_map": [int(x) for x in sample.step_map],
                "decoded_tokens": decode_tokens_for_sample(sample, tokenizer),
                "uniform_plain_value": detect_uniform_series(token_metrics["plain_token_values"]),
                "uniform_rb_value": detect_uniform_series(token_metrics["rb_token_values"]),
            }
        )
    return summary


def build_main_pipeline_simulation(
    *,
    question: str,
    ground_truth_answer: Optional[str],
    prompt: str,
    dataset_name: str,
    outputs_name: str,
    task_reward_summary: Dict[str, Any],
    samples: List[SampleView],
) -> Dict[str, Any]:
    sample_stage_record: Dict[str, Any] = {
        "question": question,
        "ground_truth_answer": ground_truth_answer,
        "prompt": prompt,
        "full_output": [sample.response for sample in samples],
        "step_map": [[int(x) for x in sample.step_map] for sample in samples],
        "response_token_ids": [[int(x) for x in sample.response_token_ids] for sample in samples],
        "extracted_output": [sample.extracted_answer for sample in samples],
        "response_length": [int(sample.response_length) for sample in samples],
    }
    if any(sample.rb_branch is not None for sample in samples):
        sample_stage_record["rb_branches"] = [sample.rb_branch for sample in samples]

    reward_stage_record = dict(sample_stage_record)
    reward_stage_record["correctness"] = [bool(sample.correctness) for sample in samples]
    reward_stage_record["raw_rewards"] = [float(sample.raw_reward) for sample in samples]
    reward_stage_record["rewards"] = [float(sample.reward) for sample in samples]

    optimization_data_preview = []
    if task_reward_summary["would_be_kept_for_train"]:
        for sample in samples:
            optimization_data_preview.append(
                {
                    "prompt": prompt,
                    "reward": float(sample.reward),
                    "response": sample.response,
                    "step_map": [int(x) for x in sample.step_map],
                    "response_token_ids": [int(x) for x in sample.response_token_ids],
                    "response_length": int(sample.response_length),
                    "task_id": 0,
                    "rb_branch": sample.rb_branch,
                }
            )

    return {
        "dataset_name": dataset_name,
        "outputs_name": outputs_name,
        "sample_stage_record": sample_stage_record,
        "reward_stage_record": reward_stage_record,
        "task_reward_summary": task_reward_summary,
        "optimization_data_preview": optimization_data_preview,
    }


def select_samples_for_report(samples: List[SampleView], max_report_samples: int) -> Tuple[List[SampleView], int]:
    if max_report_samples <= 0 or len(samples) <= max_report_samples:
        return list(samples), 0

    sorted_samples = sorted(
        samples,
        key=lambda sample: (
            not sample.is_main_branch,
            -float(abs(sample.reward)),
            -float(sample.branch_prob),
            sample.sample_index,
        ),
    )
    selected = sorted_samples[:max_report_samples]
    hidden_count = max(0, len(samples) - len(selected))
    return selected, hidden_count


def format_float(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{value:.4f}"


def interpolate_rgb(left: Tuple[int, int, int], right: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
    alpha = max(0.0, min(1.0, alpha))
    return tuple(int(round((1.0 - alpha) * l + alpha * r)) for l, r in zip(left, right))


def value_to_color(value: float, vmin: float, vmax: float) -> str:
    red = (231, 111, 81)
    white = (248, 248, 244)
    green = (76, 175, 80)

    if not math.isfinite(value):
        return "#d0d0d0"
    if abs(vmax - vmin) < EPS:
        rgb = white
    else:
        ratio = (value - vmin) / (vmax - vmin)
        if ratio <= 0.5:
            rgb = interpolate_rgb(red, white, ratio / 0.5)
        else:
            rgb = interpolate_rgb(white, green, (ratio - 0.5) / 0.5)
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def generate_token_spans(
    token_records: List[Dict[str, Any]],
    value_key: str,
    label: str,
    *,
    vmin: float,
    vmax: float,
    use_active_mask: bool,
) -> str:
    spans = []
    for record in token_records:
        active = bool(record["rb_active_for_training"]) if use_active_mask else True
        bg = value_to_color(float(record[value_key]), vmin=vmin, vmax=vmax)
        border_style = "dashed" if not active else "solid"
        opacity = "0.55" if not active else "1.0"
        tooltip = (
            f"metric={label} "
            f"pos={record['token_pos']} step={record['step_id']} "
            f"plain_adv={record['plain_advantage']:.4f} rb_adv={record['rb_advantage']:.4f} "
            f"plain_v={record['plain_value']:.4f} rb_v={record['rb_value']:.4f} "
            f"plain_q={record['plain_q_value']:.4f} rb_q={record['rb_q_value']:.4f} "
            f"plain_R={record['plain_return']:.4f} rb_R={record['rb_return']:.4f}"
        )
        spans.append(
            "<span class='tok' "
            f"title='{html.escape(tooltip)}' "
            f"style='background:{bg};border-style:{border_style};opacity:{opacity}'>"
            f"{html.escape(record['display_token'])}</span>"
        )
    return "".join(spans)


def render_html_report(
    *,
    report_path: Path,
    question_info: Dict[str, Any],
    settings: Dict[str, Any],
    task_reward_summary: Dict[str, Any],
    samples: List[SampleView],
    token_records_by_sample: Dict[int, List[Dict[str, Any]]],
    token_metrics_by_sample: Dict[int, Dict[str, Any]],
    branch_events: List[Dict[str, Any]],
    rb_summary: Dict[str, Any],
    gamma: float,
) -> None:
    metric_specs = [
        ("plain_value", "plain token value", False),
        ("rb_value", "rb-aware token value", True),
    ]
    report_samples, hidden_sample_count = select_samples_for_report(
        samples,
        max_report_samples=int(settings.get("max_report_samples", 1)),
    )
    all_values: List[float] = []
    for sample in report_samples:
        records = token_records_by_sample[sample.sample_index]
        for record in records:
            for metric_key, _, _ in metric_specs:
                all_values.append(float(record[metric_key]))
    vmin = min(all_values) if all_values else 0.0
    vmax = max(all_values) if all_values else 1.0

    sample_sections = []
    for sample in report_samples:
        records = token_records_by_sample[sample.sample_index]
        token_metrics = token_metrics_by_sample[sample.sample_index]
        drop_rows = identify_value_drop_positions(sample, token_metrics["rb_token_values"])
        metric_rows = []
        for metric_key, metric_label, use_active_mask in metric_specs:
            metric_row = generate_token_spans(
                records,
                metric_key,
                metric_label,
                vmin=vmin,
                vmax=vmax,
                use_active_mask=use_active_mask,
            )
            metric_rows.append(
                """
                <div class="token-row">
                  <div class="label">{label}</div>
                  <div class="tokens">{row}</div>
                </div>
                """.format(label=html.escape(metric_label), row=metric_row)
            )
        sample_sections.append(
            """
            <section class="sample-card">
              <h2>{sample_name}</h2>
              <div class="meta">
                <span>main_branch={is_main_branch}</span>
                <span>correctness={correctness}</span>
                <span>raw_reward={raw_reward}</span>
                <span>zscore_reward={reward}</span>
                <span>branch_prob={branch_prob}</span>
                <span>round={sampling_round}</span>
                <span>answer={answer}</span>
              </div>
              <div class="response"><pre>{response}</pre></div>
              {metric_rows}
              <div class="notes"><strong>Largest value drops:</strong> {drop_summary}</div>
            </section>
            """.format(
                sample_name=html.escape(sample.sample_name),
                is_main_branch=str(sample.is_main_branch),
                reward=format_float(sample.reward),
                raw_reward=format_float(sample.raw_reward),
                correctness=html.escape(str(sample.correctness)),
                branch_prob=format_float(sample.branch_prob),
                sampling_round=sample.sampling_round,
                answer=html.escape(sample.extracted_answer),
                response=html.escape(sample.response),
                metric_rows="".join(metric_rows),
                drop_summary=html.escape(
                    json.dumps(drop_rows, ensure_ascii=False)
                    if drop_rows
                    else "No significant value drops detected."
                ),
            )
        )

    sample_rows = []
    for sample in report_samples:
        sample_rows.append(
            "<tr>"
            f"<td>{html.escape(sample.sample_name)}</td>"
            f"<td>{sample.sample_index}</td>"
            f"<td>{sample.sampling_round}</td>"
            f"<td>{sample.is_main_branch}</td>"
            f"<td>{format_float(sample.branch_prob)}</td>"
            f"<td>{html.escape(str(sample.correctness))}</td>"
            f"<td>{sample.response_length}</td>"
            f"<td>{html.escape(sample.extracted_answer)}</td>"
            "</tr>"
        )

    branch_rows = []
    for event in branch_events:
        branch_rows.append(
            "<tr>"
            f"<td>{event['token_pos']}</td>"
            f"<td>{event['expansion_step']}</td>"
            f"<td>{event['uncertainty']:.4f}</td>"
            f"<td>{event['actual_token_id']}</td>"
            f"<td>{html.escape(json.dumps(event['selected_branches'], ensure_ascii=False))}</td>"
            "</tr>"
        )

    html_body = f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Single TraDo RB Value Probe</title>
  <style>
    body {{
      font-family: Menlo, Consolas, monospace;
      margin: 24px;
      color: #222;
      background: #faf9f6;
    }}
    h1, h2 {{
      margin: 0 0 12px 0;
    }}
    .top-grid {{
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 20px;
      margin-bottom: 20px;
    }}
    .panel {{
      background: white;
      border: 1px solid #ddd;
      border-radius: 10px;
      padding: 16px;
    }}
    .kv {{
      margin: 0 0 8px 0;
      line-height: 1.4;
    }}
    .legend {{
      height: 18px;
      border-radius: 8px;
      background: linear-gradient(90deg, #e76f51 0%, #f8f8f4 50%, #4caf50 100%);
      margin: 8px 0 6px 0;
      border: 1px solid #ddd;
    }}
    .legend-labels {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: #555;
    }}
    .sample-card {{
      background: white;
      border: 1px solid #ddd;
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 18px;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      color: #555;
      margin-bottom: 10px;
      font-size: 13px;
    }}
    .response pre {{
      white-space: pre-wrap;
      background: #fcfcfc;
      padding: 10px;
      border-radius: 8px;
      border: 1px solid #eee;
      margin: 0 0 14px 0;
    }}
    .token-row {{
      display: grid;
      grid-template-columns: 140px 1fr;
      gap: 10px;
      align-items: start;
      margin-bottom: 10px;
    }}
    .label {{
      font-weight: 700;
      padding-top: 3px;
    }}
    .tokens {{
      line-height: 2.0;
    }}
    .tok {{
      display: inline-block;
      padding: 2px 5px;
      margin: 2px 2px;
      border: 1px solid rgba(0, 0, 0, 0.18);
      border-radius: 6px;
      white-space: pre-wrap;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border: 1px solid #ddd;
      padding: 6px 8px;
      text-align: left;
      vertical-align: top;
    }}
    .notes {{
      color: #555;
      line-height: 1.5;
    }}
  </style>
</head>
<body>
  <h1>Single TraDo RB Value Probe</h1>
  <div class="top-grid">
    <div class="panel">
      <div class="kv"><strong>Question source:</strong> {html.escape(str(question_info["source"]))}</div>
      <div class="kv"><strong>Question:</strong> {html.escape(str(question_info["question"]))}</div>
      <div class="kv"><strong>Gold answer:</strong> {html.escape(str(question_info["answer"]))}</div>
      <div class="kv"><strong>Gamma:</strong> {gamma:.4f}</div>
      <div class="kv"><strong>Main sample index:</strong> {rb_summary.get("main_sample_index")}</div>
      <div class="kv"><strong>Num side branches:</strong> {rb_summary.get("num_side_branches")}</div>
      <div class="kv"><strong>Expansion probs:</strong> {html.escape(json.dumps(rb_summary.get("expansion_probs", {}), ensure_ascii=False))}</div>
      <div class="kv"><strong>Would be kept for train:</strong> {task_reward_summary["would_be_kept_for_train"]}</div>
      <div class="kv"><strong>Correct proportion:</strong> {task_reward_summary["proportion_correct"]:.4f}</div>
    </div>
    <div class="panel">
      <div class="kv"><strong>Model:</strong> {html.escape(str(settings["model"]))}</div>
      <div class="kv"><strong>Budget:</strong> {settings["budget"]}</div>
      <div class="kv"><strong>Max new tokens:</strong> {settings["max_new_tokens"]}</div>
      <div class="kv"><strong>Sampling:</strong> temp={settings["temperature"]}, top_k={settings["top_k"]}, top_p={settings["top_p"]}</div>
      <div class="kv"><strong>RB:</strong> rb_top_k={settings["rb_top_k"]}, dynamic_threshold={settings["dynamic_threshold"]}, max_points={settings["rb_max_expansion_points"]}</div>
      <div class="kv"><strong>Rewards:</strong> raw={html.escape(json.dumps(task_reward_summary["raw_rewards"]))} zscore={html.escape(json.dumps(task_reward_summary["zscore_rewards"]))}</div>
      <div class="kv"><strong>Legend:</strong> lower value on the left, higher value on the right</div>
      <div class="legend"></div>
      <div class="legend-labels"><span>{vmin:.4f}</span><span>{vmax:.4f}</span></div>
    </div>
  </div>

  <div class="panel" style="margin-bottom: 20px;">
    <h2>Value Comparison</h2>
    <div class="notes">
      <div>This report focuses on the same sample under different value estimators.</div>
      <div>`rl_reward.py` still gives one scalar reward per response; token-level variation here comes from the token-level value estimate built from continuation outcomes.</div>
      <div>`plain token value` uses unweighted prefix-matched continuation outcomes; `rb-aware token value` uses branch-prob weighted continuation outcomes.</div>
      <div>Shown samples: {len(report_samples)} / {len(samples)}. Hidden samples: {hidden_sample_count}.</div>
    </div>
  </div>

  <div class="panel" style="margin-bottom: 20px;">
    <h2>Shown Samples</h2>
    <table>
      <thead>
        <tr>
          <th>sample</th>
          <th>index</th>
          <th>round</th>
          <th>main_branch</th>
          <th>branch_prob</th>
          <th>correctness</th>
          <th>response_length</th>
          <th>extracted_output</th>
        </tr>
      </thead>
      <tbody>
        {"".join(sample_rows)}
      </tbody>
    </table>
  </div>

  <div class="panel" style="margin-bottom: 20px;">
    <h2>RB Expansion Points</h2>
    <table>
      <thead>
        <tr>
          <th>token_pos</th>
          <th>expansion_step</th>
          <th>uncertainty</th>
          <th>actual_token_id</th>
          <th>selected_branches</th>
        </tr>
      </thead>
      <tbody>
        {"".join(branch_rows) if branch_rows else "<tr><td colspan='5'>No RB side branches were generated.</td></tr>"}
      </tbody>
    </table>
  </div>

  {"".join(sample_sections)}
</body>
</html>
"""

    report_path.write_text(html_body, encoding="utf-8")


def run_sampling_round(
    *,
    round_index: int,
    seed_base: int,
    round_budget: int,
    prompt: str,
    question_info: Dict[str, Any],
    config: Dict[str, Any],
    model_name: str,
    tensor_parallel_size: int,
    block_size: int,
    gpu_memory_utilization: float,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    denoising_steps_per_block: int,
    dynamic_threshold: float,
    max_active: int,
    rb_top_k: int,
    rb_max_expansion_points: int,
    gamma: float,
    sample_index_offset: int,
) -> Dict[str, Any]:
    set_seed(int(seed_base + round_index - 1))
    main_sampling_params = build_sampling_params(
        config,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        block_size=block_size,
        denoising_steps_per_block=denoising_steps_per_block,
        dynamic_threshold=dynamic_threshold,
        collect_rb_candidates=True,
        rb_top_k=rb_top_k,
    )
    main_outputs = run_generation(
        [prompt],
        model_name=model_name,
        tensor_parallel_size=tensor_parallel_size,
        block_size=block_size,
        gpu_memory_utilization=gpu_memory_utilization,
        sampling_params=main_sampling_params,
        max_active=1,
    )
    if not main_outputs:
        raise RuntimeError(f"Sampling round {round_index} returned no main outputs.")

    main_output = main_outputs[0]
    branch_requests, branch_metas, branch_events = create_branch_requests(
        main_output=main_output,
        budget=round_budget,
        rb_dynamic_threshold=dynamic_threshold,
        rb_max_expansion_points=max(0, int(rb_max_expansion_points)),
        event_prefix=f"round{round_index}_",
    )

    branch_outputs: List[Dict[str, Any]] = []
    if branch_requests:
        branch_sampling_params = build_sampling_params(
            config,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            block_size=block_size,
            denoising_steps_per_block=denoising_steps_per_block,
            dynamic_threshold=dynamic_threshold,
            collect_rb_candidates=False,
            rb_top_k=0,
        )
        branch_outputs = run_generation(
            branch_requests,
            model_name=model_name,
            tensor_parallel_size=tensor_parallel_size,
            block_size=block_size,
            gpu_memory_utilization=gpu_memory_utilization,
            sampling_params=branch_sampling_params,
            max_active=max(1, min(max_active, len(branch_requests))),
        )

    samples: List[SampleView] = []
    main_meta = {
        "branch_prob": 1.0,
        "is_main_branch": True,
        "branch_mode": "main",
        "t": -1,
        "expansion_step": None,
        "actual_token_id": None,
        "alt_token_id": None,
        "snapshot_id": None,
        "frozen_response_positions": [],
        "selection_uncertainty": 0.0,
    }
    samples.append(
        build_sample(
            sample_index=sample_index_offset,
            sample_name=f"round_{round_index}_main",
            sampling_round=round_index,
            task_id="single-task",
            prompt=prompt,
            output_item=main_output,
            gold_answer=question_info["answer"],
            rb_branch=main_meta,
            gamma=gamma,
        )
    )

    for idx, output_item in enumerate(branch_outputs, start=1):
        branch_meta = branch_metas[idx - 1] if idx - 1 < len(branch_metas) else None
        samples.append(
            build_sample(
                sample_index=sample_index_offset + idx,
                sample_name=f"round_{round_index}_branch_{idx}",
                sampling_round=round_index,
                task_id="single-task",
                prompt=prompt,
                output_item=output_item,
                gold_answer=question_info["answer"],
                rb_branch=branch_meta,
                gamma=gamma,
            )
        )

    rb_summary = compute_rb_returns_for_group(samples, gamma=gamma)
    return {
        "samples": samples,
        "branch_events": branch_events,
        "rb_summary": rb_summary,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    config_path = Path(args.config)
    config = load_yaml_config(config_path)
    question_info = select_question_and_answer(args)
    if question_info.get("answer") is None:
        print("Warning: no gold answer was found. Rewards will fall back to 0.0, so value comparison will be weak.")

    model_name = pick_value(args.model, config, "model.pretrained_model", "Gen-Verse/TraDo-4B-Instruct")
    dataset_name = Path(args.data).stem if args.data else "MATH500"
    outputs_name = "rl-" + model_name.replace("/", ".") + "-" + dataset_name
    budget = max(1, int(args.budget))
    max_new_tokens = int(pick_value(args.max_new_tokens, config, "rollout.max_token", 128))
    temperature = float(pick_value(args.temperature, config, "rollout.temperature", 1.0))
    top_k = int(pick_value(args.top_k, config, "rollout.top_k", 0))
    top_p = float(pick_value(args.top_p, config, "rollout.top_p", 1.0))
    block_size = int(pick_value(args.block_size, config, "rollout.block_size", 4))
    denoising_steps_per_block = int(
        pick_value(args.denoising_steps_per_block, config, "rollout.denoising_steps_per_block", 4)
    )
    dynamic_threshold = float(pick_value(args.dynamic_threshold, config, "rollout.rb_dynamic_threshold", 0.9))
    tensor_parallel_size = int(pick_value(args.tensor_parallel_size, config, "rollout.tensor_parallel_size", 1))
    gpu_memory_utilization = float(
        pick_value(args.gpu_memory_utilization, config, "rollout.gpu_memory_utilization", 0.9)
    )
    max_active = int(pick_value(args.max_active, config, "rollout.max_active", 1))
    rb_top_k = int(pick_value(args.rb_top_k, config, "rollout.rb_top_k", 5))
    start_with_think = bool(args.start_with_think) or bool(nested_get(config, "rollout.start_with_think", False))
    prompt = build_prompt(question_info["question"], start_with_think=start_with_think)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "analysis.json"
    html_path = output_dir / "report.html"
    gamma = float(args.gamma)
    lam = float(nested_get(config, "training.lam", 1.0))

    round_result = run_sampling_round(
        round_index=1,
        seed_base=int(args.seed),
        round_budget=budget,
        prompt=prompt,
        question_info=question_info,
        config=config,
        model_name=model_name,
        tensor_parallel_size=tensor_parallel_size,
        block_size=block_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        denoising_steps_per_block=denoising_steps_per_block,
        dynamic_threshold=dynamic_threshold,
        max_active=max_active,
        rb_top_k=rb_top_k,
        rb_max_expansion_points=int(args.rb_max_expansion_points),
        gamma=gamma,
        sample_index_offset=0,
    )

    samples = round_result["samples"]
    branch_events = round_result["branch_events"]
    tokenizer = load_tokenizer(model_name)

    task_reward_summary = apply_reward_pipeline(
        samples=samples,
        config=config,
        ground_truth_answer=question_info["answer"],
        gamma=gamma,
    )
    rb_summary = compute_rb_returns_across_rounds(samples, gamma=gamma)
    token_metrics_by_sample = build_token_metrics_by_sample(
        samples,
        gamma=gamma,
        lam=lam,
    )

    token_records_by_sample: Dict[int, List[Dict[str, Any]]] = {}
    for sample in samples:
        token_records_by_sample[sample.sample_index] = build_token_records(
            sample,
            tokenizer,
            token_metrics_by_sample[sample.sample_index],
        )

    sample_summaries = summarize_samples(samples, tokenizer, token_metrics_by_sample)
    branch_result_by_event = {}
    for sample in samples:
        event_id = None
        if isinstance(sample.rb_branch, dict):
            event_id = sample.rb_branch.get("event_id")
        if event_id:
            branch_result_by_event[event_id] = {
                "sample_index": sample.sample_index,
                "sample_name": sample.sample_name,
                "reward": sample.reward,
                "correctness": sample.correctness,
                "answer": sample.extracted_answer,
            }

    enriched_branch_events = []
    for event in branch_events:
        event_copy = dict(event)
        enriched_selected = []
        for selected in event["selected_branches"]:
            enriched = dict(selected)
            enriched["result"] = branch_result_by_event.get(selected["event_id"])
            enriched_selected.append(enriched)
        event_copy["selected_branches"] = enriched_selected
        enriched_branch_events.append(event_copy)

    displayed_samples, hidden_sample_count = select_samples_for_report(
        samples,
        max_report_samples=int(args.max_report_samples),
    )
    displayed_sample_indices = [sample.sample_index for sample in displayed_samples]
    uniform_value_warnings = [
        {
            "sample_index": sample.sample_index,
            "sample_name": sample.sample_name,
            "uniform_plain_value": detect_uniform_series(token_metrics_by_sample[sample.sample_index]["plain_token_values"]),
            "uniform_rb_value": detect_uniform_series(token_metrics_by_sample[sample.sample_index]["rb_token_values"]),
        }
        for sample in samples
    ]

    analysis = {
        "question": question_info,
        "ground_truth_answer": question_info["answer"],
        "prompt": prompt,
        "settings": {
            "config": str(config_path),
            "model": model_name,
            "dataset_name": dataset_name,
            "outputs_name": outputs_name,
            "budget": budget,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "block_size": block_size,
            "denoising_steps_per_block": denoising_steps_per_block,
            "dynamic_threshold": dynamic_threshold,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_active": max_active,
            "rb_top_k": rb_top_k,
            "rb_max_expansion_points": int(args.rb_max_expansion_points),
            "max_report_samples": int(args.max_report_samples),
            "gamma": gamma,
            "lam": lam,
            "seed": int(args.seed),
            "start_with_think": start_with_think,
        },
        "task_reward_summary": task_reward_summary,
        "display_selection": {
            "displayed_sample_indices": displayed_sample_indices,
            "hidden_sample_count": hidden_sample_count,
            "selection_strategy": "show same sample with different token-value estimators; default selects main sample first",
        },
        "rb_summary": rb_summary,
        "branch_events": enriched_branch_events,
        "samples": sample_summaries,
        "token_records_by_sample": token_records_by_sample,
        "token_metrics_by_sample": token_metrics_by_sample,
        "uniform_value_warnings": uniform_value_warnings,
    }
    main_pipeline_simulation = build_main_pipeline_simulation(
        question=question_info["question"],
        ground_truth_answer=question_info["answer"],
        prompt=prompt,
        dataset_name=dataset_name,
        outputs_name=outputs_name,
        task_reward_summary=task_reward_summary,
        samples=samples,
    )

    artifact = {
        "main_pipeline_simulation": main_pipeline_simulation,
        "analysis": analysis,
    }
    json_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    render_html_report(
        report_path=html_path,
        question_info=question_info,
        settings=analysis["settings"],
        task_reward_summary=task_reward_summary,
        samples=samples,
        token_records_by_sample=token_records_by_sample,
        token_metrics_by_sample=token_metrics_by_sample,
        branch_events=enriched_branch_events,
        rb_summary=rb_summary,
        gamma=gamma,
    )

    print(f"Saved analysis JSON to {json_path}")
    print(f"Saved visualization HTML to {html_path}")
    for sample in displayed_samples:
        token_metrics = token_metrics_by_sample[sample.sample_index]
        drop_rows = identify_value_drop_positions(sample, token_metrics["rb_token_values"])
        print(
            f"Sample {sample.sample_name} correctness={sample.correctness} "
            f"plain_uniform={detect_uniform_series(token_metrics['plain_token_values'])} "
            f"rb_uniform={detect_uniform_series(token_metrics['rb_token_values'])} "
            f"top_value_drops={drop_rows[:3]}"
        )


if __name__ == "__main__":
    main()
