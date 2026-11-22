"""Resolve Slurm's /dev/nvidia allocation to UUIDs without relying on CUDA order."""
import json
import os
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET


def assigned_ids(value):
    result = []
    for part in value.split(","):
        ends = part.split("-")
        if len(ends) == 1 and ends[0].isdigit():
            result.append(int(ends[0]))
        elif len(ends) == 2 and all(x.isdigit() for x in ends):
            start, stop = map(int, ends)
            if stop < start:
                raise ValueError("Invalid Slurm GPU range")
            result.extend(range(start, stop + 1))
        else:
            raise ValueError("Unsupported SLURM_JOB_GPUS format")
    if len(result) != 2 or len(set(result)) != 2:
        raise ValueError("This experiment requires exactly two assigned GPUs")
    return result


def gpu_inventory():
    output = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=30)
    return {int(gpu.findtext("minor_number")): {
        "uuid": gpu.findtext("uuid"), "pci_bus_id": gpu.get("id"),
        "free_memory": gpu.findtext("fb_memory_usage/free"),
    } for gpu in ET.fromstring(output).findall("gpu")}


def main():
    allocation = assigned_ids(os.environ["SLURM_JOB_GPUS"])
    devices = gpu_inventory()
    selected = [{"minor_number": index, **devices[index]} for index in allocation]
    print(json.dumps({"status": "SLURM_GPU_BINDING", "host": socket.gethostname(),
                      "job_id": os.environ.get("SLURM_JOB_ID"),
                      "original_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "devices": selected}), file=sys.stderr, flush=True)
    print(",".join(device["uuid"] for device in selected))


if __name__ == "__main__":
    main()
