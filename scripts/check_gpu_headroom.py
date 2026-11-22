#!/usr/bin/env python3
"""Wait for model-loading headroom on the GPUs assigned by Slurm."""

import argparse
import json
import time


def wait_for_headroom(cuda, minimum_free_gib, expected_gpus=2,
                      timeout_seconds=3600, poll_seconds=30,
                      clock=time.monotonic, sleep=time.sleep):
    if minimum_free_gib <= 0 or expected_gpus < 1:
        raise ValueError("GPU count and minimum free memory must be positive")
    if timeout_seconds < 0 or poll_seconds <= 0:
        raise ValueError("Timeout must be nonnegative and polling interval positive")
    count = cuda.device_count()
    if count != expected_gpus:
        raise RuntimeError(f"Expected {expected_gpus} allocated GPUs, found {count}")
    deadline = clock() + timeout_seconds
    while True:
        devices = []
        ready = True
        for index in range(count):
            free, total = cuda.mem_get_info(index)
            ready = ready and free >= minimum_free_gib * (1024 ** 3)
            devices.append({"device": index, "free_gib": round(free / 1024 ** 3, 2),
                            "total_gib": round(total / 1024 ** 3, 2)})
        print(json.dumps({"status": "GPU_MEMORY_READY" if ready else "WAITING_FOR_GPU_MEMORY",
                          "minimum_free_gib": minimum_free_gib, "devices": devices}), flush=True)
        if ready:
            return
        remaining = deadline - clock()
        if remaining <= 0:
            raise RuntimeError("Allocated GPUs still lack required free memory; model loading was not attempted")
        sleep(min(poll_seconds, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-free-gib", type=float, default=80)
    parser.add_argument("--expected-gpus", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=3600)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    import torch

    wait_for_headroom(torch.cuda, **vars(args))


if __name__ == "__main__":
    main()
