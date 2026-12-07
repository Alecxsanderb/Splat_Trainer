# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import yaml

import dataclasses

from dataclasses import dataclass
from pathlib import Path

@dataclass(kw_only=True)
class TrainConfig:

    scene: str
    run_name: str
    device: str = "cpu"
    iterations: int = 7000
    seed: int = 42
    init: str = "sfm"
    fixed_view: int | None = None
    renderer: str = "tiled"
    K: int = 64 # compositor chunk size
    checkpoint: bool = True # whether to use torch checkpoint to save memory
    sh_interval: int = 1000
    save_interval: int = 1000 # how often to save the splat
    downsample: int = 8

    # learning rates
    lr_xyz_init: float = 1.6e-4
    lr_xyz_final: float = 1.6e-6
    lr_xyz_max_steps: int = 30000 # default to full run
    lr_dc: float = 2.5e-3
    lr_rest: float = 1.25e-4
    lr_opacity: float = 5e-3
    lr_scale: float = 1e-3
    lr_rotation: float = 0.05 # might change

    log_interval: int = 50 # how often to log loss

def load_config(path) -> TrainConfig:
    with open(path) as f:
        data = yaml.safe_load(f)

    if data == None:
        raise ValueError(f"{path} is not a valid path")

    fields = {f.name for f in dataclasses.fields(TrainConfig)}

    # if any keys in the yaml file aren't recognized
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f"invalid config file {unknown}")

    return TrainConfig(**data)

def save_config(cfg, run_dir: Path | str): 
    config = dataclasses.asdict(cfg)

    folder_path = Path(run_dir)
    file_path = folder_path / "config.yaml"

    with open(file_path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)
