# `python rl.py config=configs/rl_trado_with_value.yaml` Pipeline

This document explains the full execution path for:

```bash
python rl.py config=configs/rl_trado_with_value.yaml
```

It focuses on the TraDo + value-model RL pipeline and gives extra detail for all RB-related settings.

## 1. High-level overview

This command launches an iterative RL loop driven by [`rl.py`](../rl.py) and configured by [`configs/rl_trado_with_value.yaml`](../configs/rl_trado_with_value.yaml).

For each training step, the pipeline does:

1. Sample responses with [`sample/trado_rl_rollout.py`](../sample/trado_rl_rollout.py).
2. Score those responses with [`reward/rl_reward.py`](../reward/rl_reward.py).
3. Train the value model with [`train/train_trado_value.py`](../train/train_trado_value.py).
4. Train the policy model with [`train/train_trado_policy.py`](../train/train_trado_policy.py).
5. Periodically run evaluation rollouts and evaluation reward scoring.

In this config, the main model is `Gen-Verse/TraDo-4B-Instruct`, the project directory is `rl_trado_with_value`, and rollout data is written under `rl_trado_with_value/temp_data/`.

## 2. Entry point behavior in `rl.py`

[`rl.py`](../rl.py) performs four important setup actions before the training loop starts:

### 2.1 Load and merge config

- `OmegaConf.from_cli()` reads CLI overrides.
- `OmegaConf.load(cli_conf.config)` loads `configs/rl_trado_with_value.yaml`.
- The two are merged, so command-line values override YAML defaults.

### 2.2 Detect whether a separate value model exists

Because `model.value_base_model` is present, `rl.py` enables the two-model path:

- value model training is enabled
- policy training is enabled
- value-model initialization is run when `start_from_scratch=True`

### 2.3 Initialize output folders and result logs

When `experiment.start_from_scratch=True`, `rl.py` creates:

- `rl_trado_with_value/results/`
- empty result files for RL and evaluation metrics

### 2.4 Initialize the value model

On a fresh run, `rl.py` calls:

```bash
python train/init_sdar_value_model.py config=../configs/rl_trado_with_value.yaml experiment.current_epoch=1
```

This script creates `rl_trado_with_value/ckpt/optimized_value/` by:

- loading `model.value_base_model`
- wrapping the base causal LM with a scalar `value_head`
- zero-initializing the `value_head`
- saving the initialized checkpoint

Note:

- The TraDo pipeline reuses `init_sdar_value_model.py`.
- The repo also contains `train/init_trado_value_model.py`, but `rl.py` does not call it.
- In practice, the two init scripts are currently near-identical in structure.

## 3. The step loop

The main loop runs from:

- `experiment.current_epoch=1`
- through `experiment.total_step=80`

At each step `i`, [`rl.py`](../rl.py) executes:

```text
sample(train) -> reward(train) -> train(value) -> train(policy) -> optional evaluation
```

Because `dataset.data_type=math`, the code path is:

- no code execution stage
- no process-reward stage
- standard reward computation based on math answer correctness

## 4. Stage A: rollout sampling

Training rollout is done by [`sample/trado_rl_rollout.py`](../sample/trado_rl_rollout.py).

### 4.1 Input dataset selection

The script:

- loads the training dataset named by `dataset.train_dataset` (`MATH_train`)
- optionally shards across nodes
- randomly selects `rollout.num_task_per_step=64` tasks per RL step

Each selected task gets a prompt rendered from the math template.

### 4.2 Base rollout settings

Important rollout parameters in this config:

- `tensor_parallel_size: 1`
- `max_active: 64`
- `num_task_per_step: 64`
- `num_response_per_task: 16`
- `temperature: 1.0`
- `max_token: 2000`
- `block_size: 4`
- `denoising_steps_per_block: 4`
- `top_p: 1.0`
- `top_k: 0`
- `remasking_strategy: low_confidence_static`
- `dynamic_threshold: 0.9`

These are passed into JetEngine-style generation workers created inside `run_generation()`.

### 4.3 What RB rollout changes

With `rollout.rb_rollout: True`, rollout changes from:

- generating `num_response_per_task` independent samples directly

to:

- generating one main sequence first
- analyzing uncertain positions on that sequence
- creating alternative branches from those positions
- generating suffixes for those branches
- padding or duplicating results until each task still has `num_response_per_task` outputs

So RB is a branching rollout strategy, not a replay buffer.

## 5. RB rollout in detail

RB logic lives in [`sample/trado_rl_rollout.py`](../sample/trado_rl_rollout.py).

### 5.1 Stage 1: generate one main trajectory per prompt

When RB is enabled:

- the script sends only one prompt per task into generation
- each task records one main output
- that main output is marked with:

```json
{"branch_prob": 1.0, "is_main_branch": true}
```

The generated `steps` array is also saved. This `step_map` describes when each token became unmasked in the diffusion-style decoding process.

### 5.2 Expansion-point selection

After the main sequence is generated, the script chooses candidate branch points from the response.

For each response:

- it scans all response positions that have `rb_candidates`
- it computes uncertainty as `1 - top_probs[0]`
- it keeps only positions that also carry a replay snapshot and at least one alternative token
- it sorts them globally by:
  - uncertainty descending
  - first-unmask step ascending
  - token position ascending

This means RB now branches from the most uncertain response locations across the whole sample, not just the earliest-unmasked location in each block.

If there are more than `rollout.rb_max_expansion_points` candidates, the list is truncated after sorting.

### 5.3 Replay snapshot at an expansion point

For each newly unmasked completion token, JetEngine records a block-step replay snapshot containing:

- committed prefix token ids before the current block
- the current block state after that denoise step
- block-local first-unmask steps
- the denoising step counters
- the response positions already frozen on the main branch

RB uses that snapshot later to replay from the exact post-step state where token `t` was first accepted.

### 5.4 Alternative token selection

The script computes:

- `top_probs, top_ids = torch.topk(probs, k=rb_top_k)`
- uncertainty `= 1 - top_probs[0]`

Expansion points are sorted by uncertainty descending.

Then, for each candidate point:

- if the uncertainty is below threshold, it is skipped
- otherwise, alternative next tokens are considered
- the original token is excluded
- each kept alternative becomes a replay branch request

Branch generation stops once the branch budget is exhausted:

```text
budget = num_response_per_task - 1
```

So with `num_response_per_task=16`, each task can create up to 15 side branches in addition to the main branch.

### 5.5 Side-branch metadata

Each side branch stores metadata like:

```json
{
  "branch_prob": <probability of chosen alternative token>,
  "is_main_branch": false,
  "t": <expansion token position>,
  "expansion_step": <main-branch denoise step at t>,
  "actual_token_id": <main-branch token>,
  "alt_token_id": <counterfactual token>,
  "snapshot_id": <replay snapshot id>,
  "frozen_response_positions": <main-branch positions already fixed>,
  "branch_mode": "post_step_replay"
}
```

This metadata is crucial later for value-target construction.

### 5.6 Stage 2: generate branch suffixes

Each branch request is then replayed by the same generation engine.

The replay semantics are:

- branch from the post-step state where `t` was first accepted
- keep other same-step accepted tokens equal to the main branch
- replace only token `t` with `alt_tok_id`
- continue denoising from that exact saved state

So the final branch response and step map come directly from replay continuation; they are no longer assembled by stitching a handcrafted prefix to a newly generated suffix.

### 5.7 Output normalization

After RB branching:

- each task collects the main branch and all generated side branches
- if fewer than `num_response_per_task` outputs exist, the script duplicates the first output until the count matches

So `num_response_per_task` is still the final per-task sample count seen by reward and training, even when RB produced fewer unique branches.

## 6. RB rollout parameters

### `rollout.rb_rollout`

- Type: boolean
- In this config: `True`
- Effect: enables the two-stage branching rollout described above

If `False`, rollout falls back to ordinary independent sampling.

### `rollout.rb_top_k`

- Type: integer
- In this config: `5`
- Effect: at each chosen expansion point, JetEngine keeps the top-`k` sampled candidates from the original denoise step

Important nuance:

- the original token is skipped
- only alternative tokens become side branches
- larger values increase branch diversity and branch count pressure

### `rollout.rb_dynamic_threshold`

- Not explicitly set in this config
- In code, it defaults to `0.9`
- The branching condition is:

```text
uncertainty = 1 - p(top1)
branch if uncertainty >= 1 - rb_dynamic_threshold
```

With the default `0.9`, this becomes approximately:

```text
branch if p(top1) <= 0.9
```

So RB only branches on relatively uncertain next-token decisions.

Important nuance:

- the YAML sets `rollout.dynamic_threshold: 0.9`
- RB branching itself reads `rollout.rb_dynamic_threshold`, not `rollout.dynamic_threshold`
- because `rb_dynamic_threshold` is absent here, the RB logic uses its hard-coded default `0.9`
- the two values happen to match in this config, so behavior is aligned by coincidence

### `rollout.num_response_per_task`

- Type: integer
- In this config: `16`
- Under RB, this is both:
  - the final number of outputs preserved per task
  - the branch budget ceiling (`1` main branch + up to `15` side branches)

### `rollout.block_size`

- Type: integer
- In this config: `4`
- Under RB, this matters twice:
  - generation uses it for blockwise denoising/remasking
  - replay snapshots are recorded at block-step boundaries of this size

Smaller block sizes usually create more frequent block-step snapshots and can expose more branchable positions.

## 7. Stage B: reward computation

Reward scoring is done by [`reward/rl_reward.py`](../reward/rl_reward.py).

### 7.1 Input artifact

Rollout writes:

- `rl_trado_with_value/temp_data/outputs-rl-<model>-MATH_train.json`

Each task entry contains:

- prompt
- full outputs
- extracted boxed answers
- response lengths
- per-output `step_map`
- per-output `rb_branches` metadata when RB is enabled

### 7.2 Correctness and normalization

For math tasks, the script:

- compares extracted answers against the ground truth
- marks overlong responses as incorrect
- z-score normalizes correctness values into rewards

### 7.3 Filtering used for training

For training mode only, tasks are skipped if their success proportion is:

- greater than `0.8`, or
- less than `0.2`

This keeps only tasks with mixed outcomes, which are more informative for RL.

### 7.4 Output artifact

The training file written by reward is:

- `rl_trado_with_value/temp_data/rl_data.json`

Each row contains:

- `prompt`
- `response`
- `reward`
- `step_map`
- `task_id`
- `rb_branch` if available

This `rb_branch` field is how RB metadata reaches the value trainer.

## 8. Stage C: value training

Value training is done by [`train/train_trado_value.py`](../train/train_trado_value.py).

### 8.1 Model sources per step

At step 1:

- policy reference model comes from `model.pretrained_model`
- value model comes from `rl_trado_with_value/ckpt/optimized_value`

At later steps:

- policy reference model comes from `rl_trado_with_value/ckpt/optimized`
- value model keeps loading from `rl_trado_with_value/ckpt/optimized_value`

### 8.2 Dataset transformation

The trainer converts each `(prompt, response, step_map)` into multiple training rows using blockwise token-selection rounds.

Each row contains:

- `extended_input_ids`
- `p_mask`
- `tok_idx_ext`
- `labels`
- placeholder `Return`

This is the TraDo/TraceRL-style fragment construction.

### 8.3 Old-value inference

The script first computes `old_values` for the current fragments.

Those values are later used for:

- clipped value loss
- return / advantage construction

### 8.4 RB-aware return aggregation

RB changes value training here, not in policy training.

The trainer groups samples by `task_id`. Within each task:

1. It identifies the main branch (`is_main_branch=True`).
2. It computes independent returns `R_star` for each sampled branch.
3. It finds side branches that diverged at expansion point `t`.
4. It reads the branch `expansion_step` from RB metadata.
5. It aggregates side-branch returns using `branch_prob`.
6. It rewrites the main branch return recursion to use the expected continuation value at expansion points.

Conceptually, the main branch target becomes:

```text
R_main(step i) = r_i + gamma * E[next-branch return]
```

instead of using only the actually sampled main continuation.

This is the core RB benefit in the current code: the value target for the main branch becomes more expectation-aware around branching points.

### 8.5 Frozen-prefix handling for side branches

For side branches, the trainer suppresses learning on the main-branch context that was already frozen before replay:

- step-level advantages before `expansion_step` are zeroed
- token-level positions listed in `frozen_response_positions` are zeroed
- those frozen token returns are set to the model’s own old value

This avoids double-counting updates on tokens that were inherited from the main branch rather than regenerated by the replay branch.

### 8.6 Saved artifact for policy training

Before value training exits, the script saves:

- `rl_trado_with_value/temp_data/rl_data.pt`

This `.pt` file contains:

- `extended_input_ids`
- `p_mask`
- `tok_idx_ext`
- `labels`
- `adv`
- metadata like `start_pos`

The policy trainer uses this file directly.

## 9. RB-related value-estimator parameters

These live under `training:` in the YAML.

### `training.use_rb_value_estimator`

- Type: boolean
- In this config: `True`

What the name suggests:

- use extra candidate-token expectations when computing value predictions

What the code actually does today:

- it loads the policy model inside `compute_old_value_parallel()`
- helper functions for RB candidate enumeration exist
- but the actual calls that would use those helpers are commented out
- training and old-value inference still use `compute_plain_values()`

So in the current implementation, this flag does not activate the candidate-based value estimator path end-to-end.

What is still RB-aware despite that:

- the return / advantage aggregation over sampled branches is active
- `rb_branch` metadata is used to alter `R_star` on the main branch and to zero side-branch prefixes

### `training.rb_topk_exact`

- Type: integer
- In this config: `3`

Intended meaning in the helper code:

- for each selected token position, evaluate the exact value contribution of the top-`k` token candidates under the policy distribution

Mechanically, the helper:

- computes softmax over policy logits
- keeps top-`k` candidates exactly
- uses their probabilities as weights

Current status:

- this only matters inside the currently unused helper path

### `training.rb_tail_mass_threshold`

- Type: float
- In this config: `0.1`

Intended meaning in the helper code:

- after reserving the exact top-`k` mass, check the remaining probability mass
- if the remaining tail mass is larger than this threshold, sample one additional token from the tail
- assign that sampled tail token the full tail mass weight

This is a top-`k` exact + one-tail-sample approximation scheme.

Current status:

- defined and implemented in helper code
- not currently active in the executed value path

### `training.rb_candidate_chunk_size`

- Type: integer
- In this config: `2`

Intended meaning in the helper code:

- when evaluating many RB token substitutions with the value model, process them in chunks of this size

Tradeoff:

- smaller values reduce memory pressure
- larger values improve throughput

Current status:

- only affects the currently unused helper path

## 10. Stage D: policy training

Policy training is done by [`train/train_trado_policy.py`](../train/train_trado_policy.py).

It loads:

- `rl_trado_with_value/temp_data/rl_data.pt`

and trains on the saved `adv` tensor produced by the value stage.

RB has no special direct logic here beyond the fact that:

- the advantages were already shaped by RB-aware value-target construction

## 11. Evaluation path

Every `experiment.eval_every=10` steps, `rl.py` runs evaluation.

For this TraDo config, evaluation uses:

- `evaluation.eval_dataset: MATH500`
- `evaluation.num_response_per_task: 3`
- `evaluation.tensor_parallel_size: 4`
- `evaluation.top_k: [0, 1]`
- `evaluation.remasking_strategy: ["low_confidence_dynamic", "low_confidence_static"]`

`rl.py` loops over the evaluation remasking strategies and top-k settings, runs rollout, then runs reward scoring.

Because this is TraDo:

- evaluation still uses `sample/trado_rl_rollout.py`
- reward still uses `reward/rl_reward.py`
- no training artifacts are produced from evaluation

## 12. Artifact flow summary

For one training step, the main files are:

1. Rollout output:
   `rl_trado_with_value/temp_data/outputs-rl-<model>-MATH_train.json`
2. Reward-filtered training rows:
   `rl_trado_with_value/temp_data/rl_data.json`
3. Value-stage tensor dataset:
   `rl_trado_with_value/temp_data/rl_data.pt`
4. Updated checkpoints:
   `rl_trado_with_value/ckpt/optimized_value/`
   `rl_trado_with_value/ckpt/optimized/`

Result logs are appended under:

- `rl_trado_with_value/results/`

## 13. Practical interpretation of RB in this config

For `configs/rl_trado_with_value.yaml`, RB currently means:

1. Rollout does branching from uncertain positions in a main sampled trajectory.
2. Branch metadata and branch probabilities are preserved into training data.
3. Value training uses those sampled branches to build better expected returns around divergence points.
4. Main-branch tokens already frozen at replay time are excluded from duplicate credit assignment on side branches.
5. The more ambitious token-level RB candidate value estimator is scaffolded in code but not fully switched on in the active execution path.

So if you are trying to understand the real effect of RB for this command today, the most important place is not the helper functions for top-`k` exact expectation. The most important active behavior is:

- branch creation during rollout
- branch-prob-aware return recomputation during value training

## 14. Config cheat sheet for the most relevant RB knobs

### Active rollout RB knobs

- `rollout.rb_rollout: True`
  Enables branching rollout.
- `rollout.rb_top_k: 5`
  Number of next-token alternatives examined at a branch point.
- `rollout.num_response_per_task: 16`
  Final branch budget per task.
- `rollout.block_size: 4`
  Controls both generation blocks and RB expansion granularity.

### Active downstream RB training behavior

- `training.use_rb_value_estimator: True`
  Does not fully enable candidate-based value estimation in the current executed path, but RB branch aggregation is still active.

### Implemented but currently not actively used end-to-end

- `training.rb_topk_exact: 3`
- `training.rb_tail_mass_threshold: 0.1`
- `training.rb_candidate_chunk_size: 2`

These parameters belong to the helper path for token-level candidate expectation in the value model.
