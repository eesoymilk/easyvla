from __future__ import annotations

from easyvla.config import JobConfig


def build_finetune_cmd(config: JobConfig) -> list[str]:
    cmd = [
        "python",
        "/octo/scripts/octo_finetune.py",
        f"--pretrained_path={config.pretrained_path}",
        f"--data_dir=/data/{config.dataset_name}",
        f"--dataset_name={config.dataset_name}",
        f"--save_dir=/experiments",
        f"--batch_size={config.batch_size}",
        f"--num_steps={config.num_steps}",
    ]
    if config.freeze_transformer:
        cmd.append("--freeze_transformer")
    return cmd
