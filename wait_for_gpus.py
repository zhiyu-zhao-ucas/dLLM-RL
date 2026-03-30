import subprocess
import time
import os
import sys

def get_idle_gpus(mem_threshold=1000, util_threshold=10):
    """Returns a list of idle GPU indices."""
    try:
        # Querying index, memory used and gpu utilization
        res = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        ).decode("utf-8").strip()
    except Exception as e:
        print(f"Error querying nvidia-smi: {e}")
        return []

    idle_gpus = []
    for line in res.split("\n"):
        if not line:
            continue
        idx, mem, util = map(lambda x: int(x.strip()), line.split(","))
        if mem < mem_threshold and util < util_threshold:
            idle_gpus.append(str(idx))
    return idle_gpus

def run_command(gpus):
    gpu_str = ",".join(gpus)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_str
    
    cmd = "python rl.py config=configs/rl_trado_with_value.yaml rollout.tensor_parallel_size=1 > output_sdar.txt 2>&1"
    
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Found 4 idle GPUs ({gpu_str}). Executing command...")
    print(f"Command: {cmd}")
    
    # Using shell=True for convenience with redirection and piping if needed
    subprocess.run(cmd, shell=True, env=env)

def main():
    target_count = 4
    check_interval = 30 # seconds

    print(f"Monitoring for {target_count} idle GPUs...")
    
    while True:
        idle_gpus = get_idle_gpus()
        if len(idle_gpus) >= target_count:
            # Pick the first 4 idle GPUs
            selected_gpus = idle_gpus[:target_count]
            run_command(selected_gpus)
            break
        else:
            current_time = time.strftime('%Y-%m-%d %H:%M:%S')
            print(f"[{current_time}] Idle GPUs found: {len(idle_gpus)}/{target_count}. Retrying in {check_interval}s...", end='\r')
            time.sleep(check_interval)

if __name__ == "__main__":
    main()
