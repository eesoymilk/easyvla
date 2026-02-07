from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from easyvla.config import JobConfig
from easyvla.docker import PROJECT_ROOT, build_image, run_container
from easyvla.runners.octo import build_finetune_cmd

app = typer.Typer(name="vla", help="EasyVLA — VLA model orchestrator")


@app.command()
def build(model: str = typer.Argument("octo", help="Model to build image for")) -> None:
    """Build the Docker image for a model."""
    build_image(model)


@app.command()
def finetune(
    model: str = typer.Argument("octo", help="Model to finetune"),
    dataset: str = typer.Option(..., help="Path to RLDS dataset directory"),
    pretrained: str = typer.Option(
        "hf://rail-berkeley/octo-small-1.5", "--pretrained", help="Pretrained model path"
    ),
    batch_size: int = typer.Option(128, help="Batch size"),
    num_steps: int = typer.Option(5000, help="Number of training steps"),
    gpu: list[int] = typer.Option([0], help="GPU device IDs"),
    freeze_transformer: bool = typer.Option(False, help="Freeze pretrained transformer weights"),
    output_dir: Optional[str] = typer.Option(None, help="Output directory (auto-generated if omitted)"),
) -> None:
    """Run finetuning inside a Docker container."""
    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = str(PROJECT_ROOT / "experiments" / model / ts)

    config = JobConfig(
        model=model,
        mode="finetune",
        dataset=dataset,
        pretrained_path=pretrained,
        output_dir=output_dir,
        batch_size=batch_size,
        num_steps=num_steps,
        gpu_ids=gpu,
        freeze_transformer=freeze_transformer,
    )

    if model == "octo":
        container_cmd = build_finetune_cmd(config)
    else:
        typer.echo(f"Unknown model: {model}", err=True)
        raise typer.Exit(1)

    rc = run_container(config, container_cmd)
    raise typer.Exit(rc)


@app.command()
def doctor() -> None:
    """Check that Docker, GPU, and datasets are available."""
    ok = True

    # Docker
    if shutil.which("docker"):
        typer.echo("[ok] docker found")
    else:
        typer.echo("[FAIL] docker not found in PATH")
        ok = False

    # nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in result.stdout.strip().splitlines():
            typer.echo(f"[ok] GPU: {line.strip()}")
    except (FileNotFoundError, subprocess.CalledProcessError):
        typer.echo("[FAIL] nvidia-smi not available or no GPU detected")
        ok = False

    # Docker images
    for model in ("octo",):
        tag = f"easyvla-{model}"
        result = subprocess.run(
            ["docker", "images", "-q", tag],
            capture_output=True,
            text=True,
        )
        if result.stdout.strip():
            typer.echo(f"[ok] image {tag} exists")
        else:
            typer.echo(f"[--] image {tag} not built yet (run: vla build {model})")

    # Data directory
    data_dir = PROJECT_ROOT / "data"
    if data_dir.exists():
        datasets = [d.name for d in data_dir.iterdir() if d.is_dir()]
        typer.echo(f"[ok] data/ contains: {', '.join(datasets) or '(empty)'}")
    else:
        typer.echo("[--] data/ directory not found")

    if ok:
        typer.echo("\nAll checks passed.")
    else:
        typer.echo("\nSome checks failed. Fix the issues above before proceeding.")
