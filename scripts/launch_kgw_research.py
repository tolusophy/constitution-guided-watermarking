"""Submit the frozen research comparison once, with serialized success dependencies."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/predeployment/kgw_web_research_20261005"
manifest = json.loads((RUN / "manifest.json").read_text())
old = json.loads((ROOT / "results/predeployment/kgw_paper_context_20261005/manifest.json").read_text())
assert all(manifest[k] == old[k] for k in ("reference_hash", "test_hash", "baselines"))
for role in ("protocol", "evaluation"):
    new_config = json.loads((ROOT / manifest[role]).read_text())
    old_config = json.loads((ROOT / old[role]).read_text())
    keys = ("parameter_spaces", "max_iterations", "fixed_baselines") if role == "protocol" else ("generator",)
    assert all(new_config[k] == old_config[k] for k in keys), role
record = {"manifest": str(RUN / "manifest.json"), "jobs": []}
launch = RUN / "launch.json"
with launch.open("x") as handle:
    json.dump(record, handle, indent=2)
phases = [("search", ["search"]), ("constitutional", ["test", "--arm", "constitutional"])]
phases.extend((arm["name"], ["test", "--arm", arm["name"]]) for arm in manifest["baselines"])
previous = None
for index, (name, args) in enumerate(phases):
    command = ["sbatch", "--parsable", "--job-name=kgw_web_" + name]
    if previous:
        command.append("--dependency=afterok:" + previous)
    if index == len(phases) - 1:
        command.append("--export=ALL,RUN_COMPARISON=1")
    command.extend(["scripts/run_kgw_research.sbatch", *args])
    job_id = subprocess.check_output(command, cwd=ROOT, text=True).strip().split(";")[0]
    record["jobs"].append({"phase": name, "job_id": job_id, "afterok": previous})
    launch.write_text(json.dumps(record, indent=2) + "\n")
    previous = job_id
print(json.dumps(record, indent=2))
