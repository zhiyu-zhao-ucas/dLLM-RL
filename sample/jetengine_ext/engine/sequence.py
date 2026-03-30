from dataclasses import dataclass
from enum import Enum, auto
from itertools import count
from typing import Any
from jetengine_ext.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()      # Has a prompt part to prefill
    PREFILLING = auto()   # Is currently in a prefill model run
    DENOISING = auto()    # Is ready for or in a denoise model run
    SAVING = auto()       # Is ready for or in a save model run
    FINISHED = auto()
    
class RunType(Enum):
    PREFILL = auto()
    DENOISE = auto()


@dataclass
class ReplayBranchRequest:
    prefix_token_ids: list[int]
    num_prompt_tokens: int
    prefix_first_unmask_steps: list[int]
    intermediate_block_tokens: list[int]
    block_first_unmask_steps: list[int] | None
    current_denoising_step: int
    global_denoising_step: int
    status_after_step: SequenceStatus | str
    target_local_idx: int
    alt_tok_id: int
    frozen_response_positions: list[int]
    branch_meta: dict[str, Any] | None = None


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, prompt_token_ids: list[int], mask_token_id: int, sampling_params=SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.block_length = sampling_params.block_length
        self.prompt_token_ids = prompt_token_ids
        prompt_len = len(self.prompt_token_ids)
        
        self.num_prefill_tokens = (prompt_len // self.block_length) * self.block_length
        prefill_part = self.prompt_token_ids[:self.num_prefill_tokens]
        
        first_denoise_part = self.prompt_token_ids[self.num_prefill_tokens:]
        
        self.token_ids = prefill_part
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = prompt_len # Keep track of the original full prompt length
        
        self.intermediate_block_tokens = first_denoise_part + [mask_token_id] * (self.block_length - len(first_denoise_part))
        self.num_to_transfer = 0
        self.current_denoising_step = 0


        self.first_unmask_steps: list[int] = []
        self.block_first_unmask_steps: list[int] | None = [0] * len(self.intermediate_block_tokens)
        self.global_denoising_step = 0
        
        # initial status based on whether prefill is needed.
        if self.num_prefill_tokens > 0:
            self.status = SequenceStatus.WAITING
        else:
            self.status = SequenceStatus.DENOISING
        self.status_after_prefill = SequenceStatus.DENOISING

        # Block Diffusion parameters
        self.temperature = sampling_params.temperature
        self.stop_words = sampling_params.stop_words if sampling_params.stop_words is not None else []
        self.top_k = sampling_params.topk
        self.top_p = sampling_params.topp
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.collect_rb_candidates = sampling_params.collect_rb_candidates
        self.rb_top_k = sampling_params.rb_top_k
        self.denoising_steps = sampling_params.denoising_steps
        self.remasking_strategy = sampling_params.remasking_strategy
        self.dynamic_threshold = sampling_params.dynamic_threshold
        self.eb_threshold = sampling_params.eb_threshold
        self.mask_token_id = mask_token_id
        self.num_transfer_tokens_per_step = self._get_num_transfer_tokens()
        self.rb_candidates: list[dict[str, list[int] | list[float]] | None] | None = [] if self.collect_rb_candidates else None
        self.block_rb_candidates: list[dict[str, list[int] | list[float]] | None] | None = (
            [None] * len(self.intermediate_block_tokens) if self.collect_rb_candidates else None
        )
        self.rb_snapshots: list[dict[str, Any]] | None = [] if self.collect_rb_candidates else None
        self.branch_meta: dict[str, Any] | None = None

        # State for KV Caching
        self.num_cached_tokens = 0
        self.block_table = []

    @classmethod
    def from_replay_request(
        cls,
        request: ReplayBranchRequest,
        mask_token_id: int,
        sampling_params=SamplingParams(),
    ):
        seq = cls.__new__(cls)
        seq.seq_id = next(cls.counter)
        seq.block_length = sampling_params.block_length
        seq.prompt_token_ids = list(request.prefix_token_ids[:request.num_prompt_tokens])
        seq.num_prefill_tokens = len(request.prefix_token_ids)
        seq.token_ids = list(request.prefix_token_ids)
        seq.num_tokens = len(seq.token_ids)
        seq.num_prompt_tokens = int(request.num_prompt_tokens)

        seq.intermediate_block_tokens = list(request.intermediate_block_tokens)
        target_local_idx = int(request.target_local_idx)
        if 0 <= target_local_idx < len(seq.intermediate_block_tokens):
            seq.intermediate_block_tokens[target_local_idx] = int(request.alt_tok_id)

        seq.num_to_transfer = 0
        seq.current_denoising_step = int(request.current_denoising_step)
        seq.first_unmask_steps = list(request.prefix_first_unmask_steps)
        seq.block_first_unmask_steps = (
            list(request.block_first_unmask_steps)
            if request.block_first_unmask_steps is not None
            else None
        )
        seq.global_denoising_step = int(request.global_denoising_step)

        status_after_step = request.status_after_step
        if isinstance(status_after_step, str):
            status_after_step = SequenceStatus[status_after_step]
        seq.status_after_prefill = status_after_step
        seq.status = SequenceStatus.WAITING if seq.num_prefill_tokens > 0 else status_after_step

        seq.temperature = sampling_params.temperature
        seq.stop_words = sampling_params.stop_words if sampling_params.stop_words is not None else []
        seq.top_k = sampling_params.topk
        seq.top_p = sampling_params.topp
        seq.max_tokens = sampling_params.max_tokens
        seq.ignore_eos = sampling_params.ignore_eos
        seq.collect_rb_candidates = sampling_params.collect_rb_candidates
        seq.rb_top_k = sampling_params.rb_top_k
        seq.denoising_steps = sampling_params.denoising_steps
        seq.remasking_strategy = sampling_params.remasking_strategy
        seq.dynamic_threshold = sampling_params.dynamic_threshold
        seq.eb_threshold = sampling_params.eb_threshold
        seq.mask_token_id = mask_token_id
        seq.num_transfer_tokens_per_step = seq._get_num_transfer_tokens()
        seq.rb_candidates = [] if seq.collect_rb_candidates else None
        seq.block_rb_candidates = (
            [None] * len(seq.intermediate_block_tokens) if seq.collect_rb_candidates else None
        )
        seq.rb_snapshots = [] if seq.collect_rb_candidates else None
        seq.branch_meta = dict(request.branch_meta) if request.branch_meta is not None else None

        seq.num_cached_tokens = 0
        seq.block_table = []
        return seq

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    def _get_num_transfer_tokens(self):
        base = self.block_length // self.denoising_steps
        remainder = self.block_length % self.denoising_steps
        num_tokens = [base] * self.denoising_steps
        for i in range(remainder):
            num_tokens[i] += 1
        return num_tokens

    def start_new_block(self):
        self.current_denoising_step = 0
        self.intermediate_block_tokens = [self.mask_token_id] * self.block_length
        self.block_first_unmask_steps = [0] * self.block_length
        if self.collect_rb_candidates:
            self.block_rb_candidates = [None] * self.block_length
        self.status = SequenceStatus.DENOISING

    '''
    def commit_block(self, block_tokens: list[int]):
        # Trim block if it exceeds max_tokens or contains EOS
        final_block = []
        for token_id in block_tokens:
            if not self.ignore_eos and (token_id == self.eos_token_id or token_id in self.stop_words):
                final_block.append(token_id)
                self.status = SequenceStatus.FINISHED
                break
            if self.num_completion_tokens + len(final_block) >= self.max_tokens:
                self.status = SequenceStatus.FINISHED
                break
            final_block.append(token_id)

        self.token_ids.extend(final_block)
        self.num_tokens = len(self.token_ids)
        self.intermediate_block_tokens = []

        if self.num_tokens >= self.num_prompt_tokens + self.max_tokens:
             self.status = SequenceStatus.FINISHED'''
    





    def commit_block(self, block_tokens: list[int]):
        # 1) take token one by one, stop when EOS / reach max_tokens
        final_block = []
        k = 0
        for token_id in block_tokens:
            if not self.ignore_eos and (token_id == self.eos_token_id or token_id in self.stop_words):
                final_block.append(token_id)
                k += 1
                self.status = SequenceStatus.FINISHED
                break
            if self.num_completion_tokens + k >= self.max_tokens:
                self.status = SequenceStatus.FINISHED
                break
            final_block.append(token_id)
            k += 1

        # 2) self.token_ids
        before_ntok = self.num_tokens                     # pre length
        self.token_ids.extend(final_block)
        self.num_tokens = len(self.token_ids)
        self.intermediate_block_tokens = []

        # 3) merge first unmask step into list
        # only completion 
        if self.block_first_unmask_steps is not None:
            prompt_gap = max(0, self.num_prompt_tokens - before_ntok)
            # completion start index
            start = min(prompt_gap, k)
            if start < k:
                self.first_unmask_steps.extend(self.block_first_unmask_steps[start:k])
            self.block_first_unmask_steps = None
        if self.block_rb_candidates is not None:
            prompt_gap = max(0, self.num_prompt_tokens - before_ntok)
            start = min(prompt_gap, k)
            if start < k and self.rb_candidates is not None:
                self.rb_candidates.extend(self.block_rb_candidates[start:k])
            self.block_rb_candidates = None

        if self.num_tokens >= self.num_prompt_tokens + self.max_tokens:
            self.status = SequenceStatus.FINISHED


    




    def get_len_for_next_step(self):
        return self.num_tokens + self.block_length

    def num_new_blocks_needed(self, block_size: int) -> int:
        if not self.block_table:
            return (self.num_tokens + self.block_length + block_size - 1) // block_size

        last_block_capacity = block_size - (self.num_tokens % block_size)
        if last_block_capacity == block_size: # Current tokens perfectly fill blocks
            last_block_capacity = 0
        
        remaining_tokens_to_add = self.block_length - last_block_capacity
        if remaining_tokens_to_add <= 0:
            return 0
            
        return (remaining_tokens_to_add + block_size - 1) // block_size

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def get_block_response_positions(self):
        positions = []
        for idx in range(len(self.intermediate_block_tokens)):
            abs_pos = self.num_tokens + idx
            response_pos = abs_pos - self.num_prompt_tokens
            positions.append(response_pos if response_pos >= 0 else -1)
        return positions

    def get_frozen_response_positions(self):
        frozen = list(range(max(0, self.num_tokens - self.num_prompt_tokens)))
        if self.block_first_unmask_steps is not None:
            for response_pos, step_id in zip(self.get_block_response_positions(), self.block_first_unmask_steps):
                if response_pos >= 0 and step_id > 0:
                    frozen.append(response_pos)
        return sorted(set(frozen))

    def add_rb_snapshot(self, status_after_step: SequenceStatus | str):
        if self.rb_snapshots is None:
            return None
        status_name = status_after_step.name if isinstance(status_after_step, SequenceStatus) else str(status_after_step)
        snapshot = {
            "prefix_token_ids": list(self.token_ids),
            "num_prompt_tokens": int(self.num_prompt_tokens),
            "prefix_first_unmask_steps": list(self.first_unmask_steps),
            "intermediate_block_tokens": list(self.intermediate_block_tokens),
            "block_first_unmask_steps": (
                list(self.block_first_unmask_steps)
                if self.block_first_unmask_steps is not None
                else None
            ),
            "current_denoising_step": int(self.current_denoising_step),
            "global_denoising_step": int(self.global_denoising_step),
            "status_after_step": status_name,
            "block_response_positions": self.get_block_response_positions(),
            "frozen_response_positions": self.get_frozen_response_positions(),
        }
        snapshot_id = len(self.rb_snapshots)
        self.rb_snapshots.append(snapshot)
        return snapshot_id

    '''
    def __getstate__(self):
        # Simplified for multiprocessing; customize as needed
        return (self.seq_id, self.status, self.token_ids, self.num_tokens, self.num_prompt_tokens, 
                self.num_cached_tokens, self.block_table, self.intermediate_block_tokens, self.current_denoising_step)

    def __setstate__(self, state):
        (self.seq_id, self.status, self.token_ids, self.num_tokens, self.num_prompt_tokens, 
         self.num_cached_tokens, self.block_table, self.intermediate_block_tokens, self.current_denoising_step) = state'''
    
    def __getstate__(self):
        # Keep TP worker payload compact: RB metadata is only consumed on the
        # main process after scheduler.postprocess and does not need to cross
        # the shared-memory boundary used by ModelRunner.
        return (self.seq_id, self.status, self.token_ids, self.num_tokens, self.num_prompt_tokens, 
                self.num_cached_tokens, self.block_table, self.intermediate_block_tokens, self.current_denoising_step,
                self.first_unmask_steps, self.block_first_unmask_steps, self.global_denoising_step)

    def __setstate__(self, state):
        (self.seq_id, self.status, self.token_ids, self.num_tokens, self.num_prompt_tokens, 
         self.num_cached_tokens, self.block_table, self.intermediate_block_tokens, self.current_denoising_step,
         self.first_unmask_steps, self.block_first_unmask_steps, self.global_denoising_step) = state
        self.status_after_prefill = SequenceStatus.DENOISING
        self.collect_rb_candidates = False
        self.rb_top_k = 0
        self.rb_candidates = None
        self.block_rb_candidates = None
        self.rb_snapshots = None
        self.branch_meta = None
    
    
