import subprocess
import multiprocessing
from itertools import product
import os
import glob

def get_result_filename_pattern(params):
    alpha_user_b_enable = 0  # default
    alpha = 10  # default
    model, dataset, neg_ratio = params
    return f"{alpha_user_b_enable}_{alpha}_{neg_ratio}_{dataset}_{model}_*.json"

def experiment_exists(params):
    pattern = os.path.join("results", get_result_filename_pattern(params))
    existing_files = glob.glob(pattern)
    if existing_files:
        print(f"Experiment already exists for params: {params}")
        return True
    return False

def run_experiment(params):
    model, dataset, neg_ratio, gpu_id = params
    if experiment_exists((model, dataset, neg_ratio)):
        return
    
    cmd = [
        "python", "train.py",
        "--model", model,
        "--dataset", dataset,
        "--neg_ratio", str(neg_ratio),
        "--top_k", "5,10,20",
        "--device", f"cuda:{gpu_id}"
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd)

def worker(experiment_queue, gpu_id):
    while not experiment_queue.empty():
        params = experiment_queue.get()
        if params is None:
            break
        run_experiment(params + (gpu_id,))

if __name__ == "__main__":
    available_gpus = [0, 1, 2, 3]

    models = ["mf", "mfsm"]
    datasets= ["ciao"]
    neg_ratios = [4]
    experiments = list(product(models, datasets, neg_ratios))

    experiment_queue = multiprocessing.Queue()

    for experiment in experiments:
        experiment_queue.put(experiment)

    processes = []

    for gpu_id in available_gpus:
        p = multiprocessing.Process(target=worker, args=(experiment_queue, gpu_id))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("All experiments finished.")
