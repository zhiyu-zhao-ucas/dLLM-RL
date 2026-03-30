import os as _os
_os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")




# Consolidate all caches into the local high-speed disk (NVMe or /dev/shm)
# Local high-speed cache (NVMe or /dev/shm)
_cache_root = "/dev/shm/torch_cache"       # or "/local_nvme/torch_cache"
_os.makedirs(_cache_root, exist_ok=True)
_os.environ["TORCH_EXTENSIONS_DIR"] = _os.path.join(_cache_root, "torch_extensions")
_os.environ["TRITON_CACHE_DIR"]      = _os.path.join(_cache_root, "triton")
# Keep Hugging Face artifacts in a persistent cache instead of tmpfs.
_os.environ.setdefault("HF_HOME", _os.path.expanduser("~/.cache/huggingface"))
_os.environ["XDG_CACHE_HOME"]        = _cache_root
_os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")



_os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
_os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
_os.environ.pop("NCCL_BLOCKING_WAIT", None)
_os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)

import os
import re
import json
from termcolor import cprint
import random
import torch.multiprocessing as mp
import numpy as np
from jinja2 import Template
import torch
import sys
import gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import DictConfig, ListConfig, OmegaConf
def get_config():
    cli_conf = OmegaConf.from_cli()
    yaml_conf = OmegaConf.load(cli_conf.config)
    conf = OmegaConf.merge(yaml_conf, cli_conf)
    return conf



# obtain prompt
def get_prompt(data_i):
    return Template(system_prompts).render(problem = data_i["question"])

def extract_final_boxed_answer(s: str):
    tag = r'\boxed{'
    start = s.rfind(tag)          # last \boxed{
    if start == -1:
        return "Can not extract the answer!"

    i = start + len(tag)
    depth = 1                    # we are already inside one '{'
    buf = []

    while i < len(s) and depth:
        ch = s[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:       # matching '}' for the opening \boxed{
                break
        buf.append(ch)
        i += 1

    return ''.join(buf) if depth == 0 else "Can not extract the answer!"




def extract_code(full_output):
    matches = re.findall(r"```python(.*?)```", full_output, re.DOTALL)
    if matches:
        code_output = matches[-1].strip()
    else:
        code_output = "We can not extract the code in the output. "
    return code_output


def get_data_chunk(data, num_node, node_idx):
    total = len(data)
    chunk_size = (total + num_node - 1) // num_node 
    start_idx = node_idx * chunk_size
    end_idx = min((node_idx + 1) * chunk_size, total)
    return data[start_idx:end_idx]


import socket

def _patch_safe_destroy():
    import torch.distributed as dist
    _real_destroy = dist.destroy_process_group
    def _safe_destroy(group=None):
        try:
            if not dist.is_available():
                return
            try:
                if not dist.is_initialized():
                    return
            except Exception:
                return
            _real_destroy(group)
        except AssertionError:
            pass
    dist.destroy_process_group = _safe_destroy



def _llm_worker_run(args):
    (model_path, tp, block_size, sampling_kwargs, vis_ids,
     prompts_slice, indices_slice, enforce_eager, max_active, store_port, gpu_util) = args

    import os
    # 1) Setup environment (critical for correct worker behavior)
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.pop("NCCL_BLOCKING_WAIT", None)
    os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, vis_ids))
    #os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"/tmp/torch_ext_worker_{store_port}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(store_port)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # 1.1) Create a per-worker `sitecustomize.py` and inject it into PYTHONPATH 
    # (this must be done before importing torch/jetengine)
    patch_dir = f"/tmp/je_site_{store_port}"
    os.makedirs(patch_dir, exist_ok=True)
    patch_file = os.path.join(patch_dir, "sitecustomize.py")
    # Important: the content must start at column 0 (no indentation)!
    with open(patch_file, "w") as _f:
        _f.write(
            "import os\n"
            "import torch.distributed as dist\n"
            "_real = dist.init_process_group\n"
            "def _wrapped(backend, init_method=None, *args, **kwargs):\n"
            "    port = os.environ.get('JE_TCP_PORT')\n"
            "    if port and isinstance(init_method, str) and init_method.startswith('tcp://localhost:2333'):\n"
            "        init_method = f'tcp://127.0.0.1:{port}'\n"
            "    return _real(backend, init_method, *args, **kwargs)\n"
            "dist.init_process_group = _wrapped\n"
        )
    os.environ["PYTHONPATH"] = patch_dir + (":" + os.environ["PYTHONPATH"] if "PYTHONPATH" in os.environ else "")
    os.environ["JE_TCP_PORT"] = str(store_port)

    # 2) Import torch and patch the current worker process
    import torch
    import torch.distributed as dist
    _patch_dist_port(store_port)   # Patch port binding for this process
    _patch_safe_destroy()          # Avoid AssertionError in destroy_process_group
    torch.cuda.set_device(0)       # From this worker’s perspective, cuda:0 is the first visible device

    # For debugging: print the worker’s CUDA_VISIBLE_DEVICES and assigned port
    print(f"[worker pid={os.getpid()}] CVD={os.environ['CUDA_VISIBLE_DEVICES']}, port={store_port}, prompts={len(prompts_slice)}", flush=True)

    # 3) Import jetengine and create the engine 
    # (child processes inherit the sitecustomize patch)
    from jetengine_ext.llm import LLM
    from jetengine_ext.sampling_params import SamplingParams

    llm = LLM(
        model_path,
        enforce_eager=enforce_eager,
        tensor_parallel_size=tp,
        mask_token_id=151669,
        block_length=block_size,
        gpu_memory_utilization=gpu_util
    )
    sp = SamplingParams(**sampling_kwargs)
    outs = llm.generate_streaming(prompts_slice, sp, max_active=max_active)
    #seq = [o["text"] for o in outs]
    #print(outs[0]["first_unmask_times"])
    records = []
    for j, o in enumerate(outs):
        records.append((
            indices_slice[j],          # Global index (used to restore original order)
            o["text"],                 # Generated text
            o.get("first_unmask_times", None),  # Optional time series aligned with completion tokens
            o.get("token_ids", None),
            o.get("rb_candidates", None),
            o.get("rb_snapshots", None),
        ))

    try:
        if hasattr(llm, "exit"):
            llm.exit()
        elif hasattr(llm, "shutdown"):
            llm.shutdown()
    except Exception:
        pass

    return records



def _llm_worker_entry(args, out_q):
    import traceback, os
    try:
        res = _llm_worker_run(args)
        out_q.put(("ok", res))
    except Exception:
        out_q.put(("err", {
            "pid": os.getpid(),
            "port": args[9],  # store_port
            "traceback": traceback.format_exc(),
        }))


def _find_free_port():
    s = socket.socket(); s.bind(('', 0))
    p = s.getsockname()[1]; s.close()
    return p

def _patch_dist_port(port: int):
    import torch.distributed as _dist
    _real_init = _dist.init_process_group

    def _wrapped(backend, init_method=None, *args, **kwargs):
        # jetengine internally hardcodes "tcp://localhost:2333" — replace the port here
        if isinstance(init_method, str) and init_method.startswith("tcp://localhost:2333"):
            init_method = f"tcp://127.0.0.1:{port}"
        return _real_init(backend, init_method, *args, **kwargs)

    _dist.init_process_group = _wrapped


import random 
def random_select(data_list, random_k):
    data_list = random.sample(data_list, random_k)
    return data_list

if __name__ == "__main__":



    tp = int(get_config().rollout.tensor_parallel_size)  # Or check after loading config

    if tp == 1:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
        # These two are NCCL’s own variables, keep using the NCCL_ prefix
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
    else:
        # For multi-GPU communication, do not disable P2P/IB;
        # also clean up related variables (both old and new names)
        for k in [
            "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE",
            "TORCH_NCCL_BLOCKING_WAIT", "TORCH_NCCL_ASYNC_ERROR_HANDLING",
            "NCCL_BLOCKING_WAIT", "NCCL_ASYNC_ERROR_HANDLING",
        ]:
            os.environ.pop(k, None)



    from transformers import AutoTokenizer

    # --- graceful shutdown & unique port ---
    import os, sys, atexit, signal, torch.distributed as dist


    # 2) Automatically set compile architecture according to the local GPU
    # (do NOT hardcode 8.0)
    def _set_arch():
        try:
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        except Exception:
            pass
    _set_arch()

    

    # 1) Use a new port at each startup to avoid conflicts with 2333
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_find_free_port())
    # (If JetEngine hardcodes tcp://localhost:2333 instead of using env://,
    # see the “special case” section at the end)

    # 2) Intercept Ctrl-C/TERM to destroy distributed groups & engine gracefully
    _llm = None
    _child_ps = []    # If you create your own mp.Process/Pool, append objects here

    def _cleanup():
        # 2.1) Shutdown JetEngine engine (if API available)
        global _llm
        try:
            if _llm is not None:
                if hasattr(_llm, "exit"):
                    _llm.exit()
                elif hasattr(_llm, "shutdown"):
                    _llm.shutdown()
        except Exception:
            pass
        # 2.3) Kill/join child processes
        for p in _child_ps:
            try:
                if hasattr(p, "terminate"): p.terminate()
            except Exception:
                pass
        for p in _child_ps:
            try:
                if hasattr(p, "join"): p.join(timeout=2)
            except Exception:
                pass

    atexit.register(_cleanup)
    def _sig_handler(sig, frame):
        _cleanup()
        # 130: standard exit code for SIGINT; 143: for SIGTERM
        sys.exit(130 if sig == signal.SIGINT else 143)

    signal.signal(signal.SIGINT,  _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)









    """处理prompt和参数"""
    config = get_config()

    try:
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    
    
    system_prompts = '''<|im_start|>user\n{{problem}}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n'''
    if config.rollout.start_with_think:
        system_prompts = '''<|im_start|>user\nYou need to put your final answer in \\boxed{}. This is the problem:\n{{problem}}<|im_end|>\n<|im_start|>assistant<think>\n'''


    project_name = config.experiment.project

    if config.experiment.current_epoch == 1:
        pretrained_model = config.model.pretrained_model
    else:
        pretrained_model = "../" + project_name + "/ckpt/" + config.model.optimized_name

    code_task = False
    if config.experiment.function == "train":
        dataset = config.dataset.train_dataset
        k_sample = config.rollout.num_response_per_task

        if config.dataset.data_type == "code":
            code_task = True
            system_prompts_function = '''<|im_start|>user\n{{problem}}\nPlace your code within a single Python code block ```python ```. Do not include more than one code block. <|im_end|>\n<|im_start|>assistant\n'''
            system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant\n'''
            if config.rollout.start_with_think:
                system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant<think>\n'''

        outputs_name = "rl-" + pretrained_model.replace("/", ".") + "-" + dataset
        
    elif config.experiment.function == "evaluation":
        dataset = config.evaluation.eval_dataset
        if config.evaluation.data_type == "code":
            code_task = True
            system_prompts_function = '''<|im_start|>user\n{{problem}}\nPlace your code within a single Python code block ```python ```. Do not include more than one code block. <|im_end|>\n<|im_start|>assistant\n'''
            system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant\n'''
            if config.rollout.start_with_think:
                system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant<think>\n'''

        k_sample = config.evaluation.num_response_per_task

        config.rollout.tensor_parallel_size = config.evaluation.tensor_parallel_size
        config.rollout.max_active = config.evaluation.max_active
        config.rollout.max_token = config.evaluation.max_token
        config.rollout.remasking_strategy = config.evaluation.remasking_strategy
        config.rollout.dynamic_threshold = config.evaluation.dynamic_threshold
        config.rollout.denoising_steps_per_block = config.evaluation.denoising_steps_per_block
        config.rollout.temperature = config.evaluation.temperature
        config.rollout.top_p = config.evaluation.top_p
        config.rollout.top_k = config.evaluation.top_k
        config.rollout.block_size = config.evaluation.block_size

        outputs_name = "eval-" + pretrained_model.replace("/", ".") + "-" + dataset
    

    """前面都是在处理prompt和参数"""
    

    with open("../data/" + dataset + ".json", 'r') as f:
        data = json.load(f)
    #data = [data[i] for i in range(8)]

    num_node = config.experiment.num_node
    node_index = config.experiment.node_index
    if num_node > 1:
        if config.experiment.function == "train":
            random.shuffle(data)
        data = get_data_chunk(data, num_node, node_index)


    if config.experiment.function == "train":
        random_select_num = config.rollout.num_task_per_step
        random_select_num = int(random_select_num / num_node)
        random_select_num = min(random_select_num, len(data))
        data = random_select(data, random_select_num)
    num = len(data)

    model_path = os.path.expanduser(pretrained_model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # Initialize the LLM

    block_size = config.rollout.block_size
    
    # --------------------------- RB Logic Start ---------------------------
    rb_enabled = getattr(config.rollout, "rb_rollout", False)
    rb_top_k   = getattr(config.rollout, "rb_top_k", 3)
    rb_dynamic_threshold = getattr(config.rollout, "rb_dynamic_threshold", 0.9)
    rb_max_expansion_points = getattr(config.rollout, "rb_max_expansion_points", 32)

    if rb_enabled:
        cprint(f"RB Rollout Enabled: dynamically branching up to {config.rollout.num_response_per_task} samples...", "yellow")
    # --------------------------- RB Logic End ---------------------------

    # initialization
    generation_prompts = []
    prefix_list = []
    index_list = []

    for i in range(num):
        # preprocess
        if code_task:
            if data[i]["test_method"] == "stdio":
                system_prompts = system_prompts_stdio
                prefix_list = prefix_list + [None] * k_sample
            else:
                system_prompts = system_prompts_function + data[i]["prefix"]
                prefix_list = prefix_list + [data[i]["prefix"]] * k_sample
        
        base_prompt = get_prompt(data[i])
        
        if rb_enabled:
            generation_prompts.append(base_prompt)
            index_list.append(i)
        else:
            generation_prompts.extend([base_prompt] * k_sample)
            index_list.extend([i] * k_sample)
            
        data[i]["full_output"] = []
        data[i]["step_map"] = []
        data[i]["response_token_ids"] = []
        data[i]["extracted_output"] = []
        data[i]["response_length"] = []
        data[i]["prompt"] = base_prompt
        if rb_enabled:
            data[i]["rb_branches"] = [] # Store branch metadata

    




    def run_generation(
        prompts_to_run,
        indices_to_run,
        collect_rb_candidates=False,
        max_groups_override=None,
        max_active_override=None,
        retry_depth=0,
    ):
        cprint(f"rb_enabled={rb_enabled}, num_prompts={len(prompts_to_run)}, tensor_parallel_size={config.rollout.tensor_parallel_size}, max_active={config.rollout.max_active}, block_size={block_size}, top_k={config.rollout.top_k}, top_p={config.rollout.top_p}, temperature={config.rollout.temperature}, remasking_strategy={config.rollout.remasking_strategy}, dynamic_threshold={config.rollout.dynamic_threshold}", "cyan")
        N_gen = len(prompts_to_run)
        if N_gen == 0:
            return []
            
        shuffled_idx = list(range(N_gen))
        random.shuffle(shuffled_idx)
        shuffled_prompts = [prompts_to_run[i] for i in shuffled_idx]
        shuffled_original = [indices_to_run[i] for i in shuffled_idx]

        import torch, math
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd:
            visible_gpus = [x.strip() for x in cvd.split(",") if x.strip() != ""]
            device_ids = [int(x) for x in visible_gpus]         
        else:
            device_ids = list(range(torch.cuda.device_count()))

        def _sort_devices_by_free_memory(device_list):
            if len(device_list) <= 1:
                return device_list
            try:
                import subprocess
                cmd = [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free",
                    "--format=csv,noheader,nounits",
                ]
                raw = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
                free_by_gpu = {}
                for line in raw.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 2:
                        continue
                    try:
                        free_by_gpu[int(parts[0])] = int(parts[1])
                    except ValueError:
                        continue
                ranked = sorted(
                    device_list,
                    key=lambda gpu_id: free_by_gpu.get(int(gpu_id), -1),
                    reverse=True,
                )
                if ranked != device_list:
                    cprint(
                        f"Reordered GPUs by free memory: {device_list} -> {ranked}",
                        "yellow",
                    )
                return ranked
            except Exception as exc:
                cprint(f"Could not query GPU free memory, keeping original order: {exc}", "yellow")
                return device_list

        device_ids = _sort_devices_by_free_memory(device_ids)
        
        gpu_num = len(device_ids)     
        tp = int(config.rollout.tensor_parallel_size)
        if tp > 1:
            ngroups = 1
        else:
            ngroups = max(1, gpu_num // max(1, tp))
        ngroups = min(ngroups, max(1, N_gen))
        if max_groups_override is not None:
            ngroups = min(ngroups, max(1, int(max_groups_override)))
        config_max_groups = getattr(config.rollout, "max_generation_groups", None)
        if config_max_groups is not None:
            ngroups = min(ngroups, max(1, int(config_max_groups)))
        
        groups = [ device_ids[i*tp : (i+1)*tp] for i in range(ngroups) ]

        sampling_kwargs = dict(
            temperature          = config.rollout.temperature,
            topk                 = config.rollout.top_k,
            topp                 = config.rollout.top_p,
            max_tokens           = config.rollout.max_token,
            collect_rb_candidates= collect_rb_candidates,
            rb_top_k             = rb_top_k if collect_rb_candidates else 0,
            remasking_strategy   = config.rollout.remasking_strategy,
            block_length         = block_size,
            denoising_steps      = config.rollout.denoising_steps_per_block,
            dynamic_threshold    = config.rollout.dynamic_threshold
        )
        max_active_local = int(max_active_override) if max_active_override is not None else config.rollout.max_active

        def _chunk_by_groups(lst, ng):
            L = len(lst)
            if ng <= 1: return [lst]
            chunk_size = math.ceil(L / ng)
            return [ lst[i*chunk_size : min((i+1)*chunk_size, L)] for i in range(ng) ]

        prompt_chunks = _chunk_by_groups(shuffled_prompts, ngroups)
        index_chunks  = _chunk_by_groups(shuffled_original, ngroups)

        seq_pairs = []

        enforce_eager_local = False if tp > 1 else True

        if ngroups == 1:
            from jetengine_ext.llm import LLM
            from jetengine_ext.sampling_params import SamplingParams

            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, groups[0]))
            torch.cuda.set_device(0)

            llm = LLM(
                model_path,
                enforce_eager=enforce_eager_local,
                tensor_parallel_size=tp,
                mask_token_id=151669,
                block_length=block_size,
                gpu_memory_utilization=getattr(config.rollout, "gpu_memory_utilization", 0.7)
            )
            sampling_params = SamplingParams(**sampling_kwargs)
            try:
                outputs = llm.generate_streaming(
                    prompt_chunks[0],
                    sampling_params,
                    max_active=max_active_local,
                )
                for j, o in enumerate(outputs):
                    seq_pairs.append((
                        index_chunks[0][j],
                        o["text"],
                        o.get("first_unmask_times", None),
                        o.get("token_ids", None),
                        o.get("rb_candidates", None),
                        o.get("rb_snapshots", None),
                    ))
            finally:
                try:
                    if hasattr(llm, "exit"):
                        llm.exit()
                    elif hasattr(llm, "shutdown"):
                        llm.shutdown()
                except Exception:
                    pass
            return seq_pairs

        # Use multiprocessing only when we truly have multiple groups.
        ctx = mp.get_context("spawn")

        def _find_free_port():
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", 0))
                return s.getsockname()[1]

        base_port = _find_free_port()
        import random as rand
        store_ports = [base_port + g * 10 + rand.randint(0, 5) for g in range(ngroups)]

        out_q = ctx.Queue()
        procs = []
        for g in range(ngroups):
            if len(prompt_chunks[g]) == 0: continue
            args = (
                model_path, tp, block_size, sampling_kwargs, groups[g],
                prompt_chunks[g], index_chunks[g],
                enforce_eager_local, max_active_local, store_ports[g],
                getattr(config.rollout, "gpu_memory_utilization", 0.7)
            )
            p = ctx.Process(target=_llm_worker_entry, args=(args, out_q), daemon=False)
            p.start()
            procs.append(p)
            _child_ps.append(p)  

        import queue
        results_needed = len(procs)
        results_got = 0
        while results_got < results_needed:
            try:
                kind, payload = out_q.get(timeout=1800)
            except queue.Empty:
                dead = [p for p in procs if not p.is_alive()]
                if dead:
                    raise RuntimeError("Workers died without returning results.")
                continue

            if kind == "ok":
                seq_pairs.extend(payload)
                results_got += 1
            else: 
                for p in procs:
                    if p.is_alive(): p.terminate()
                err_tb = payload.get("traceback", "Unknown")
                for p in procs:
                    p.join(timeout=5)
                _child_ps.clear()

                is_oom = ("CUDA out of memory" in err_tb) or ("OutOfMemoryError" in err_tb)
                if is_oom:
                    next_ngroups = max(1, ngroups // 2) if ngroups > 1 else ngroups
                    next_max_active = max(1, max_active_local // 2) if max_active_local > 1 else max_active_local
                    can_retry = (
                        retry_depth < 3 and (
                            next_ngroups < ngroups or next_max_active < max_active_local
                        )
                    )
                    if can_retry:
                        cprint(
                            f"Generation worker OOM; retrying with ngroups={next_ngroups}, max_active={next_max_active}",
                            "yellow",
                        )
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        return run_generation(
                            prompts_to_run,
                            indices_to_run,
                            collect_rb_candidates=collect_rb_candidates,
                            max_groups_override=next_ngroups,
                            max_active_override=next_max_active,
                            retry_depth=retry_depth + 1,
                        )

                raise RuntimeError(f"Worker failed: {err_tb}")

        for p in procs:
            p.join()
        _child_ps.clear()

        return seq_pairs

    def normalize_rb_candidate(candidate):
        if not candidate:
            return None
        token_ids = candidate.get("token_ids") or []
        probs = candidate.get("probs") or []
        usable = min(len(token_ids), len(probs))
        if usable == 0:
            return None
        return token_ids[:usable], probs[:usable]

    def get_candidate_snapshot(candidate, snapshots):
        if not candidate:
            return None, None
        snapshot_id = candidate.get("snapshot_id", None)
        local_idx = candidate.get("local_idx", None)
        if snapshot_id is None or local_idx is None:
            return None, None
        if snapshot_id < 0 or snapshot_id >= len(snapshots):
            return None, None
        return snapshots[snapshot_id], int(local_idx)

    if rb_enabled:
        from jetengine_ext.engine.sequence import ReplayBranchRequest

        cprint("Stage 1: Generating original sequences...", "green")
        initial_seq_pairs = run_generation(
            generation_prompts,
            list(range(len(generation_prompts))),
            collect_rb_candidates=True,
        )

        # Cleanup after Stage 1
        gc.collect()
        torch.cuda.empty_cache()

        branch_requests = []
        branch_original_idx = []
        branch_metadata = []

        temp_outputs = {i: [] for i in range(num)}
        temp_steps = {i: [] for i in range(num)}
        temp_token_ids = {i: [] for i in range(num)}
        temp_branches = {i: [] for i in range(num)}

        cprint(f"Processing {len(initial_seq_pairs)} initial sequences with JetEngine RB candidates...", "yellow")

        for seq_i, (orig_idx, text, steps, token_ids, rb_candidates, rb_snapshots) in enumerate(initial_seq_pairs):
            task_idx = index_list[orig_idx]
            temp_outputs[task_idx].append(text)
            temp_steps[task_idx].append(steps if steps else [])
            temp_token_ids[task_idx].append(list(token_ids or []))
            temp_branches[task_idx].append({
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
            })

            step_map = list(steps or [])
            completion_token_ids = list(token_ids or [])
            candidate_list = list(rb_candidates or [])
            snapshot_list = list(rb_snapshots or [])
            usable = min(len(step_map), len(completion_token_ids), len(candidate_list))

            if k_sample <= 1 or usable == 0 or not snapshot_list:
                continue

            step_map = step_map[:usable]
            completion_token_ids = completion_token_ids[:usable]
            candidate_list = candidate_list[:usable]

            point_uncertainties = []
            for t in range(usable):
                candidate = candidate_list[t]
                candidate_info = normalize_rb_candidate(candidate)
                if candidate_info is None:
                    continue
                snapshot, local_idx = get_candidate_snapshot(candidate, snapshot_list)
                if snapshot is None:
                    continue
                point_top_ids, point_top_probs = candidate_info
                actual_tok = int(completion_token_ids[t])
                alt_candidates = [
                    (int(tok_id), float(tok_prob))
                    for tok_id, tok_prob in zip(point_top_ids, point_top_probs)
                    if int(tok_id) != actual_tok
                ]
                if not alt_candidates:
                    continue
                uncertainty = 1.0 - float(point_top_probs[0])
                if uncertainty < (1.0 - rb_dynamic_threshold):
                    continue
                point_uncertainties.append((
                    uncertainty,
                    int(step_map[t]),
                    t,
                    int(candidate.get("snapshot_id")),
                    local_idx,
                    snapshot,
                    actual_tok,
                    alt_candidates,
                ))

            point_uncertainties.sort(key=lambda x: (-x[0], x[1], x[2]))
            if rb_max_expansion_points > 0:
                point_uncertainties = point_uncertainties[:rb_max_expansion_points]

            budget = k_sample - 1
            for unc, expansion_step, t, snapshot_id, local_idx, snapshot, actual_tok, alt_candidates in point_uncertainties:
                if budget <= 0:
                    break
                block_response_positions = list(snapshot.get("block_response_positions") or [])
                if local_idx < 0 or local_idx >= len(block_response_positions):
                    continue
                if block_response_positions[local_idx] != t:
                    continue

                frozen_positions = sorted({
                    int(pos)
                    for pos in (snapshot.get("frozen_response_positions") or [])
                    if isinstance(pos, (int, np.integer)) and int(pos) >= 0 and int(pos) != t
                })

                for alt_tok_id, alt_prob in alt_candidates:
                    if budget <= 0:
                        break
                    branch_meta = {
                        "branch_prob": float(alt_prob),
                        "is_main_branch": False,
                        "t": t,
                        "expansion_step": expansion_step,
                        "actual_token_id": actual_tok,
                        "alt_token_id": int(alt_tok_id),
                        "snapshot_id": snapshot_id,
                        "frozen_response_positions": frozen_positions,
                        "branch_mode": "post_step_replay",
                        "selection_uncertainty": float(unc),
                    }
                    branch_requests.append(ReplayBranchRequest(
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
                        target_local_idx=int(local_idx),
                        alt_tok_id=int(alt_tok_id),
                        frozen_response_positions=frozen_positions,
                        branch_meta=branch_meta,
                    ))
                    branch_original_idx.append(task_idx)
                    branch_metadata.append(branch_meta)
                    budget -= 1

        cprint("Stage 2: Generating branch suffixes...", "green")
        branched_seq_pairs = run_generation(branch_requests, list(range(len(branch_requests))))

        for local_branch_idx, text, steps, token_ids, _, _ in branched_seq_pairs:
            task_idx = branch_original_idx[local_branch_idx]
            temp_outputs[task_idx].append(text)
            temp_steps[task_idx].append(steps if steps else [])
            temp_token_ids[task_idx].append(list(token_ids or []))
            temp_branches[task_idx].append(dict(branch_metadata[local_branch_idx]))
            
        restored_outputs = []
        restored_steps = []
        restored_token_ids = []
        index_list_restored = []
        
        for i in range(num):
            while len(temp_outputs[i]) < k_sample:
                 temp_outputs[i].append(temp_outputs[i][0])
                 temp_steps[i].append(temp_steps[i][0])
                 temp_token_ids[i].append(temp_token_ids[i][0])
                 temp_branches[i].append({
                     "branch_prob": 1.0,
                     "is_main_branch": False,
                     "branch_mode": "duplicate_fallback",
                     "t": -1,
                     "expansion_step": None,
                     "actual_token_id": None,
                     "alt_token_id": None,
                     "snapshot_id": None,
                     "frozen_response_positions": [],
                     "selection_uncertainty": 0.0,
                 })
            
            for j in range(k_sample):
                restored_outputs.append(temp_outputs[i][j])
                restored_steps.append(temp_steps[i][j])
                restored_token_ids.append(temp_token_ids[i][j])
                data[i]["rb_branches"].append(temp_branches[i][j])
                index_list_restored.append(i)
                
        index_list = index_list_restored

    else:
        cprint("start generation...", "green")
        seq_pairs = run_generation(generation_prompts, list(range(len(generation_prompts))))
        restored_outputs = [None] * len(generation_prompts)
        restored_steps   = [None] * len(generation_prompts)
        restored_token_ids = [None] * len(generation_prompts)
        for orig_idx, text, steps, token_ids, _, _ in seq_pairs:
            restored_outputs[orig_idx] = text
            restored_steps[orig_idx] = steps
            restored_token_ids[orig_idx] = list(token_ids or [])

    cprint("generation job done!", "green")






    def get_token_lengths(strings, tokenizer):
        pad_token = tokenizer.pad_token

        escaped = re.escape(pad_token)
        pattern = rf"(?:{escaped})+"
        remove_pattern = escaped

        collapse_re = re.compile(pattern)

        lengths = []
        for s in strings:
            s_clean = collapse_re.sub(lambda _: pad_token if isinstance(pad_token, str) else '', s)
            s_clean = re.sub(remove_pattern, '', s_clean)
            lengths.append(len(tokenizer.encode(s_clean, add_special_tokens=False)))
        return lengths

    response_length = get_token_lengths(restored_outputs, tokenizer)
    mean_response_length = sum(response_length) / len(response_length)




    # process generated codes
    i = 0
    for full_output in restored_outputs:
        if code_task:
            if data[int(i/k_sample)]["test_method"] == "function":
                extracted_output = extract_code(prefix_list[i] + full_output)
            else:
                extracted_output = extract_code(full_output)
        else:
            extracted_output = extract_final_boxed_answer(full_output)
        index_i = index_list[i]
        data[index_i]["full_output"].append(full_output)
        step_map_i = restored_steps[i] if restored_steps[i] is not None else []
        token_ids_i = restored_token_ids[i] if restored_token_ids[i] is not None else []
        #print(step_map_i)
        data[index_i]["step_map"].append(step_map_i)
        data[index_i]["response_token_ids"].append(token_ids_i)
        data[index_i]["extracted_output"].append(extracted_output)
        data[index_i]["response_length"].append(response_length[i])
        i += 1

    # output the data
    if num_node > 1:
        output_file_name = "../" + project_name + f"/temp_data/outputs-{node_index}-" + outputs_name + ".json"
    else:
        output_file_name = "../" + project_name + "/temp_data/outputs-" + outputs_name + ".json"
    os.makedirs(os.path.dirname(output_file_name), exist_ok=True)
    with open(output_file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
