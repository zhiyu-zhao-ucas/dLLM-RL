import os as _os
_os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

_cache_root = "/dev/shm/torch_cache"
_os.makedirs(_cache_root, exist_ok=True)
_os.environ["TORCH_EXTENSIONS_DIR"] = _os.path.join(_cache_root, "torch_extensions")
_os.environ["TRITON_CACHE_DIR"] = _os.path.join(_cache_root, "triton")
_os.environ.setdefault("HF_HOME", _os.path.expanduser("~/.cache/huggingface"))
_os.environ["XDG_CACHE_HOME"] = _cache_root
_os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
_os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
_os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
_os.environ.pop("NCCL_BLOCKING_WAIT", None)
_os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)

import argparse
import atexit
import json
import random
import sys
from pathlib import Path

import torch
from jinja2 import Template
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parent
SAMPLE_ROOT = REPO_ROOT / "sample"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(SAMPLE_ROOT))

from sample.jetengine_ext.engine.sequence import RunType
from sample.jetengine_ext.llm import LLM
from sample.jetengine_ext.sampling_params import SamplingParams


TRADO_MASK_TOKEN_ID = 151669
MATH_PROMPT = """<|im_start|>user
{{problem}}
Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>
<|im_start|>assistant
"""
MATH_PROMPT_WITH_THINK = """<|im_start|>user
You need to put your final answer in \\boxed{}. This is the problem:
{{problem}}<|im_end|>
<|im_start|>assistant<think>
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect TraDo diffusion-generation logits shapes and probability-mass concentration."
    )
    parser.add_argument("--config", type=str, default="configs/rl_trado.yaml")
    parser.add_argument("--data", type=str, default="data/MATH500.json")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--few-token-threshold", type=int, default=32)
    parser.add_argument("--rb-topk-exact", type=int, default=3)
    parser.add_argument("--rb-tail-mass-threshold", type=float, default=0.1)
    parser.add_argument("--rb-tail-samples", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    return parser.parse_args()


def load_config(config_path: Path):
    return OmegaConf.load(config_path)


def select_question(data_path: Path, sample_index: int, question_override: str | None):
    if question_override is not None:
        return {
            "question": question_override,
            "answer": None,
            "source": "--question",
        }

    with data_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if sample_index < 0 or sample_index >= len(data):
        raise IndexError(f"sample_index={sample_index} is out of range for {data_path} (size={len(data)}).")

    sample = data[sample_index]
    return {
        "question": sample["question"],
        "answer": sample.get("answer"),
        "source": f"{data_path}[{sample_index}]",
    }


def build_prompt(question: str, start_with_think: bool):
    template = MATH_PROMPT_WITH_THINK if start_with_think else MATH_PROMPT
    return Template(template).render(problem=question)


def format_token(tokenizer, token_id: int):
    decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    return repr(decoded)


def format_token_list(tokenizer, token_ids):
    return [format_token(tokenizer, token_id) for token_id in token_ids]


def cumulative_mass_metrics(probs: torch.Tensor):
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)
    metrics = {}
    for threshold in (0.50, 0.80, 0.90, 0.95, 0.99):
        needed = int(torch.searchsorted(cumulative, torch.tensor(threshold, device=probs.device)).item()) + 1
        metrics[threshold] = needed
    return sorted_probs, sorted_indices, metrics


def summarize_position_probs(probs, tokenizer, title, top_n, few_token_threshold):
    sorted_probs, sorted_indices, metrics = cumulative_mass_metrics(probs)
    k_values = [1, 5, 10, 20, 50, 100, 1000]

    print(f"\n--- {title} ---")
    for k in k_values:
        if k <= probs.numel():
            mass = sorted_probs[:k].sum().item() * 100
            print(f"Top-{k:<4} mass: {mass:8.4f}%")

    print(
        "Tokens needed for mass thresholds: "
        + ", ".join(
            f"{int(threshold * 100)}%->{count}" for threshold, count in metrics.items()
        )
    )
    concentrated = metrics[0.90] <= few_token_threshold
    print(
        f"Few-token concentration (90% mass within <= {few_token_threshold} tokens): {concentrated}"
    )

    print(f"Top {min(top_n, probs.numel())} tokens:")
    for rank in range(min(top_n, probs.numel())):
        token_id = sorted_indices[rank].item()
        prob = sorted_probs[rank].item() * 100
        print(
            f"  rank={rank + 1:<2} token_id={token_id:<7} prob={prob:8.4f}% token={format_token(tokenizer, token_id)}"
        )


def summarize_rb_mass(probs, tokenizer, rb_topk_exact, rb_tail_mass_threshold, rb_tail_samples):
    exact_k = min(max(1, rb_topk_exact), int(probs.numel()))
    top_probs, top_ids = torch.topk(probs, k=exact_k, dim=-1)
    top_mass = float(top_probs.sum().item())
    tail_mass = max(0.0, 1.0 - top_mass)

    print(
        f"RB exact top-{exact_k} mass: {top_mass * 100:8.4f}% | "
        f"tail mass: {tail_mass * 100:8.4f}% | "
        f"tail threshold: {rb_tail_mass_threshold * 100:6.2f}%"
    )

    for rank in range(exact_k):
        token_id = int(top_ids[rank].item())
        prob = float(top_probs[rank].item()) * 100
        print(
            f"  rb_exact rank={rank + 1:<2} token_id={token_id:<7} prob={prob:8.4f}% token={format_token(tokenizer, token_id)}"
        )

    if tail_mass <= rb_tail_mass_threshold or exact_k >= int(probs.numel()):
        print("  rb_tail_sample: skipped")
        return

    tail_probs = probs.clone()
    tail_probs.scatter_(0, top_ids, 0.0)
    tail_norm = float(tail_probs.sum().item())
    if tail_norm <= 0:
        print("  rb_tail_sample: skipped (zero tail mass after masking top-k)")
        return

    normalized_tail = tail_probs / tail_norm
    tail_sample_count = max(1, rb_tail_samples)
    sampled_tail_ids = torch.multinomial(normalized_tail, num_samples=tail_sample_count, replacement=True)
    sampled_tail_tokens = [format_token(tokenizer, int(token_id.item())) for token_id in sampled_tail_ids]
    sampled_tail_probs = [float(normalized_tail[token_id].item()) * 100 for token_id in sampled_tail_ids]
    print(
        f"  rb_tail_sample_count={tail_sample_count} sampled_token_ids={sampled_tail_ids.tolist()}"
    )
    for sample_idx, (token_str, prob) in enumerate(zip(sampled_tail_tokens, sampled_tail_probs), start=1):
        print(f"    rb_tail_sample[{sample_idx}] normalized_prob={prob:8.4f}% token={token_str}")


def build_sampling_params(config, max_new_tokens: int):
    return SamplingParams(
        temperature=float(config.rollout.temperature),
        topk=int(config.rollout.top_k),
        topp=float(config.rollout.top_p),
        max_tokens=max_new_tokens,
        remasking_strategy=str(config.rollout.remasking_strategy),
        block_length=int(config.rollout.block_size),
        denoising_steps=int(config.rollout.denoising_steps_per_block),
        dynamic_threshold=float(config.rollout.dynamic_threshold),
    )


def build_llm(config, model_name: str, tensor_parallel_size: int | None, gpu_memory_utilization: float):
    tp = int(tensor_parallel_size or config.rollout.tensor_parallel_size)
    enforce_eager = tp == 1
    return LLM(
        model_name,
        enforce_eager=enforce_eager,
        tensor_parallel_size=tp,
        mask_token_id=TRADO_MASK_TOKEN_ID,
        block_length=int(config.rollout.block_size),
        gpu_memory_utilization=gpu_memory_utilization,
    )


def get_probs_from_scheduler(llm, seq, logits_slice: torch.Tensor):
    if seq.top_k > 0:
        return llm.scheduler.sample_pipe(
            logits_slice,
            temperature=seq.temperature,
            top_k=seq.top_k,
            top_p=seq.top_p,
        )
    return llm.scheduler.sample_pipe_topk0(
        logits_slice,
        temperature=seq.temperature,
        top_p=seq.top_p,
    )


def infer_rows_per_sequence(logits: torch.Tensor, scheduled_seqs):
    total_rows = int(logits.shape[0])
    num_seqs = len(scheduled_seqs)
    if num_seqs == 0:
        return 0
    if total_rows % num_seqs == 0:
        return total_rows // num_seqs
    return 1


def positions_to_analyze(masked_positions, rows_per_seq: int):
    if rows_per_seq <= 0 or not masked_positions:
        return []
    if rows_per_seq == 1:
        return [(0, masked_positions)]
    limited = masked_positions[:rows_per_seq]
    return [(row_idx, [block_pos]) for row_idx, block_pos in enumerate(limited)]


def safe_llm_exit(llm):
    if llm is None:
        return
    model_runner = getattr(llm, "model_runner", None)
    if model_runner is not None:
        llm.exit()


def print_sequence_bootstrap(llm, seq, prompt: str):
    prompt_token_ids = llm.tokenizer.encode(prompt)
    prefill_part = prompt_token_ids[:seq.num_prefill_tokens]
    first_denoise_part = prompt_token_ids[seq.num_prefill_tokens:]

    print("\n=== Stage 0: Request Construction ===")
    print(f"Sequence id: {seq.seq_id}")
    print(f"Initial status: {seq.status.name}")
    print(f"Prompt char length: {len(prompt)}")
    print(f"Prompt token count: {len(prompt_token_ids)}")
    print(f"Prompt token ids: {prompt_token_ids}")
    print(f"Prompt tokens: {format_token_list(llm.tokenizer, prompt_token_ids)}")
    print(f"Configured block_length: {seq.block_length}")
    print(f"Configured denoising_steps: {seq.denoising_steps}")
    print(f"Transfer schedule per denoise step: {seq.num_transfer_tokens_per_step}")
    print(f"Prompt split into prefill tokens: {len(prefill_part)}")
    print(f"Prefill token ids: {prefill_part}")
    print(f"Prefill tokens: {format_token_list(llm.tokenizer, prefill_part)}")
    print(f"Residual prompt tokens entering first diffusion block: {first_denoise_part}")
    print(f"Residual prompt tokens: {format_token_list(llm.tokenizer, first_denoise_part)}")
    print(f"Initial intermediate block token ids: {seq.intermediate_block_tokens}")
    print(f"Initial intermediate block tokens: {format_token_list(llm.tokenizer, seq.intermediate_block_tokens)}")
    print(
        f"Sampling: temperature={seq.temperature} top_k={seq.top_k} top_p={seq.top_p} "
        f"remasking_strategy={seq.remasking_strategy} dynamic_threshold={seq.dynamic_threshold} "
        f"max_tokens={seq.max_tokens}"
    )


def print_runtime_state(llm, seq, title: str):
    print(f"\n=== {title} ===")
    print(f"Sequence id: {seq.seq_id}")
    print(f"Status: {seq.status.name}")
    print(f"num_tokens={seq.num_tokens} num_prompt_tokens={seq.num_prompt_tokens} num_completion_tokens={seq.num_completion_tokens}")
    print(f"num_cached_tokens={seq.num_cached_tokens} num_cached_blocks={seq.num_cached_blocks}")
    print(f"block_table={seq.block_table}")
    print(f"current_denoising_step={seq.current_denoising_step} global_denoising_step={seq.global_denoising_step}")
    print(f"intermediate_block_token_ids={seq.intermediate_block_tokens}")
    print(f"intermediate_block_tokens={format_token_list(llm.tokenizer, seq.intermediate_block_tokens)}")
    print(f"completion_token_ids={seq.completion_token_ids}")
    print(f"completion_tokens={format_token_list(llm.tokenizer, seq.completion_token_ids)}")


def inspect_generation(llm, top_n: int, few_token_threshold: int, rb_topk_exact: int, rb_tail_mass_threshold: float, rb_tail_samples: int):
    step_index = 0

    while not llm.is_finished():
        scheduled_seqs, run_type = llm.scheduler.schedule()
        if scheduled_seqs is None:
            break

        logits = llm.model_runner.call("run", scheduled_seqs, run_type)

        if run_type == RunType.PREFILL:
            print("\n=== PREFILL ===")
            print(f"Scheduled sequences: {len(scheduled_seqs)}")
            print(f"Logits shape: {tuple(logits.shape)}")
            print("Interpretation: [num_prefill_tokens_in_batch, vocab_size]")
            for prefill_idx, scheduled_seq in enumerate(scheduled_seqs):
                print_runtime_state(llm, scheduled_seq, f"Stage 1: Prefill Before Postprocess (seq[{prefill_idx}])")
                print(
                    f"  seq[{prefill_idx}] prompt_tokens={scheduled_seq.num_prompt_tokens} "
                    f"num_prefill_tokens={scheduled_seq.num_prefill_tokens} "
                    f"initial_block_tokens={scheduled_seq.intermediate_block_tokens}"
                )
            llm.scheduler.postprocess(scheduled_seqs, logits, run_type)
            for prefill_idx, scheduled_seq in enumerate(scheduled_seqs):
                print_runtime_state(llm, scheduled_seq, f"Stage 2: Prefill After Postprocess (seq[{prefill_idx}])")
            continue

        block_offset = 0
        rows_per_seq = infer_rows_per_sequence(logits, scheduled_seqs)
        print(f"\n=== DENOISE STEP {step_index} ===")
        print(f"Batched logits shape: {tuple(logits.shape)}")
        print(
            f"Interpretation: [num_active_sequences * rows_per_sequence, vocab_size], "
            f"inferred rows_per_sequence={rows_per_seq}"
        )

        seq_snapshots = []
        for scheduled_seq in scheduled_seqs:
            print_runtime_state(llm, scheduled_seq, f"Stage 3: Denoise Before Sampling (step={step_index})")
            logits_slice = logits[block_offset : block_offset + rows_per_seq]
            probs = get_probs_from_scheduler(llm, scheduled_seq, logits_slice)
            previous_block = scheduled_seq.intermediate_block_tokens[:]
            current_step = scheduled_seq.current_denoising_step
            num_to_transfer = scheduled_seq.num_transfer_tokens_per_step[current_step]
            masked_positions = [
                idx for idx, token_id in enumerate(previous_block) if token_id == llm.config.mask_token_id
            ]

            print(
                f"\nSequence {scheduled_seq.seq_id}: block_logits_shape={tuple(logits_slice.shape)} "
                f"block_probs_shape={tuple(probs.shape)}"
            )
            if rows_per_seq != scheduled_seq.block_length:
                print(
                    f"Observed logits rows ({rows_per_seq}) differ from configured block_length "
                    f"({scheduled_seq.block_length}). The analysis follows the actual returned rows."
                )
            print(f"Current intermediate block token ids: {previous_block}")
            print(
                "Current intermediate block tokens: "
                + str([format_token(llm.tokenizer, token_id) for token_id in previous_block])
            )
            print(f"Masked positions this step: {masked_positions}")
            print(
                f"Remasking strategy={scheduled_seq.remasking_strategy} "
                f"planned_num_to_transfer={num_to_transfer} dynamic_threshold={scheduled_seq.dynamic_threshold}"
            )

            for row_idx, covered_positions in positions_to_analyze(masked_positions, rows_per_seq):
                covered_str = ",".join(str(pos) for pos in covered_positions)
                summarize_position_probs(
                    probs=probs[row_idx],
                    tokenizer=llm.tokenizer,
                    title=(
                        f"seq={scheduled_seq.seq_id} logits_row={row_idx} covers_block_pos={covered_str}"
                    ),
                    top_n=top_n,
                    few_token_threshold=few_token_threshold,
                )
                summarize_rb_mass(
                    probs=probs[row_idx],
                    tokenizer=llm.tokenizer,
                    rb_topk_exact=rb_topk_exact,
                    rb_tail_mass_threshold=rb_tail_mass_threshold,
                    rb_tail_samples=rb_tail_samples,
                )

            seq_snapshots.append((scheduled_seq, previous_block))
            block_offset += rows_per_seq

        llm.scheduler.postprocess(scheduled_seqs, logits, run_type)

        for scheduled_seq, previous_block in seq_snapshots:
            status_before_save = scheduled_seq.status.name
            new_block = scheduled_seq.intermediate_block_tokens[:]
            accepted_positions = [
                idx
                for idx, (old_token, new_token) in enumerate(zip(previous_block, new_block))
                if old_token != new_token
            ]
            accepted_tokens = [new_block[idx] for idx in accepted_positions]
            print(f"\nSequence {scheduled_seq.seq_id} postprocess update:")
            print(f"Accepted positions: {accepted_positions}")
            print(f"Accepted token ids: {accepted_tokens}")
            print(
                "Accepted tokens: "
                + str([format_token(llm.tokenizer, token_id) for token_id in accepted_tokens])
            )
            print(f"Updated intermediate block token ids: {new_block}")
            print(
                "Updated intermediate block tokens: "
                + str([format_token(llm.tokenizer, token_id) for token_id in new_block])
            )
            print(
                f"current_denoising_step={scheduled_seq.current_denoising_step} "
                f"global_denoising_step={scheduled_seq.global_denoising_step} "
                f"status={scheduled_seq.status.name}"
            )
            if scheduled_seq.status.name == "SAVING":
                print("Stage transition: current block is fully denoised and will be committed on the next scheduler cycle.")
            elif status_before_save == "DENOISING" and not accepted_positions:
                print("Stage transition: no new token was accepted in this denoise postprocess step.")

            print_runtime_state(llm, scheduled_seq, f"Stage 4: Denoise After Postprocess (step={step_index})")

        step_index += 1


def main():
    args = parse_args()
    config_path = (REPO_ROOT / args.config).resolve()
    data_path = (REPO_ROOT / args.data).resolve()
    config = load_config(config_path)
    sample = select_question(data_path, args.sample_index, args.question)
    prompt = build_prompt(
        question=sample["question"],
        start_with_think=bool(config.rollout.start_with_think),
    )
    model_name = str(config.model.pretrained_model)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    sampling_params = build_sampling_params(config, args.max_new_tokens)

    print("=== TraDo Diffusion Logits Inspector ===")
    print(f"Config: {config_path}")
    print(f"Model: {model_name}")
    print(f"Question source: {sample['source']}")
    print(f"Question: {sample['question']}")
    if sample["answer"] is not None:
        print(f"Reference answer: {sample['answer']}")
    print("\nPrompt used by sample/trado_sample.py:")
    print(prompt)
    print("Sampling params aligned with configs/rl_trado.yaml:")
    print(
        f"  block_length={sampling_params.block_length} denoising_steps={sampling_params.denoising_steps} "
        f"temperature={sampling_params.temperature} topk={sampling_params.topk} topp={sampling_params.topp} "
        f"remasking_strategy={sampling_params.remasking_strategy} dynamic_threshold={sampling_params.dynamic_threshold} "
        f"max_tokens={sampling_params.max_tokens}"
    )

    llm = build_llm(
        config=config,
        model_name=model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    atexit.unregister(llm.exit)
    llm.scheduler.consistent_sampling_params = True

    try:
        llm.add_request(prompt, sampling_params)
        seq = llm.scheduler.running[0]

        print("\nInitial sequence state:")
        print(f"  tokenizer_vocab_size={llm.tokenizer.vocab_size}")
        print(f"  prompt_token_count={seq.num_prompt_tokens}")
        print(f"  num_prefill_tokens={seq.num_prefill_tokens}")
        print(f"  initial_token_ids_len={seq.num_tokens}")
        print(f"  initial_intermediate_block_token_ids={seq.intermediate_block_tokens}")
        print(
            "  initial_intermediate_block_tokens="
            + str([format_token(llm.tokenizer, token_id) for token_id in seq.intermediate_block_tokens])
        )
        print(
            f"  configured block_length={seq.block_length}; actual returned denoise logits rows are probed at runtime"
        )
        print_sequence_bootstrap(llm, seq, prompt)

        inspect_generation(
            llm=llm,
            top_n=args.top_n,
            few_token_threshold=args.few_token_threshold,
            rb_topk_exact=args.rb_topk_exact,
            rb_tail_mass_threshold=args.rb_tail_mass_threshold,
            rb_tail_samples=args.rb_tail_samples,
        )

        print_runtime_state(llm, seq, "Stage 5: Final Sequence State")
        print("\n=== Final Output ===")
        print(f"Completion token ids: {seq.completion_token_ids}")
        print(f"First unmask steps: {seq.first_unmask_steps}")
        print(
            "Completion text:\n"
            + llm.tokenizer.decode(seq.completion_token_ids, skip_special_tokens=False)
        )
    finally:
        safe_llm_exit(llm)


if __name__ == "__main__":
    main()
