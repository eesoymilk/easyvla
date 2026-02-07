from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class JobConfig:
    model: str
    mode: str  # "finetune" | "train" | "infer"
    dataset: str  # path to RLDS dataset dir
    pretrained_path: str  # e.g. "hf://rail-berkeley/octo-small-1.5"
    output_dir: str  # experiments/<auto-id>/
    batch_size: int = 128
    num_steps: int = 5000
    gpu_ids: list[int] = field(default_factory=lambda: [0])
    freeze_transformer: bool = False
    extra_args: dict = field(default_factory=dict)

    @property
    def dataset_name(self) -> str:
        return Path(self.dataset).name

    @property
    def image_tag(self) -> str:
        return f"easyvla-{self.model}"

    @property
    def gpu_flag(self) -> str:
        ids = ",".join(str(g) for g in self.gpu_ids)
        return f'"device={ids}"'
