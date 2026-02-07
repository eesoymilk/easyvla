from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from easyvla.config import JobConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_image(model: str) -> None:
    dockerfile = PROJECT_ROOT / "docker" / f"{model}.Dockerfile"
    if not dockerfile.exists():
        raise FileNotFoundError(f"Dockerfile not found: {dockerfile}")

    tag = f"easyvla-{model}"
    cmd = [
        "docker",
        "build",
        "-f",
        str(dockerfile),
        "-t",
        tag,
        str(PROJECT_ROOT),
    ]
    print(f"Building image {tag} ...")
    print(f"  $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"Image {tag} built successfully.")


def run_container(config: JobConfig, container_cmd: list[str]) -> int:
    dataset_path = Path(config.dataset).resolve()
    output_path = Path(config.output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    # Save job config alongside logs
    config_dump = output_path / "job_config.json"
    config_dump.write_text(json.dumps(vars(config), indent=2, default=str))

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        config.gpu_flag,
        "-v",
        f"{dataset_path}:/data/{config.dataset_name}:ro",
        "-v",
        f"{output_path}:/experiments",
        "-e",
        f"CUDA_VISIBLE_DEVICES={','.join(str(g) for g in config.gpu_ids)}",
        config.image_tag,
    ] + container_cmd

    print(f"Running container {config.image_tag} ...")
    print(f"  $ {' '.join(cmd)}")

    # Stream output and tee to log file
    log_file = output_path / "run.log"
    with open(log_file, "w") as lf:
        ts = datetime.now().isoformat()
        lf.write(f"# Started: {ts}\n# Command: {' '.join(cmd)}\n\n")
        lf.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
            lf.flush()
        proc.wait()

    if proc.returncode != 0:
        print(f"\nContainer exited with code {proc.returncode}")
        print(f"Logs saved to: {log_file}")
    else:
        print(f"\nJob completed. Output in: {output_path}")

    return proc.returncode
