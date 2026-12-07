# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import yaml

import dataclasses

from dataclasses import dataclass
from pathlib import Path

@dataclass(kw_only=True)
class TrainConfig:

    scene: str # path to the scene data
    run_name: str
    device: str = "cpu" # use mps or cuda if possible; default to cpu
    iterations: int = 7000 # from what I can tell 30,000 is closer to standard, but 7000 default
    seed: int = 42
    init: str = "sfm"
    fixed_view: int | None = None # if None use the shuffled sampler, which is ideal
    renderer: str = "tiled" # use dense only for bug testing
    K: int = 64 # compositor chunk size
    checkpoint: bool = True # whether to use torch checkpoint to save memory
    sh_interval: int = 1000 # how often to increment active SH degree
    save_interval: int = 1000 # how often to save the splat
    downsample: int = 8

    # learning rates
    # I got these from Claude, and I think it based them on the original 3DGS paper.
    # I'd look through the original codebase but I'm pressed for time as I write
    # this comment. It would be under the 2023 INRA paper's repo though.
    # I'm not really sure how they arrived on these, but they seem to work alright
    # for me.
    lr_xyz_init: float = 1.6e-4
    lr_xyz_final: float = 1.6e-6
    lr_xyz_max_steps: int = 30000 # default to full run
    lr_dc: float = 2.5e-3
    lr_rest: float = 1.25e-4
    lr_opacity: float = 5e-3
    lr_scale: float = 1e-3
    lr_rotation: float = 0.05 # might change

    # how often to log loss
    # we don't every iteration because logging syncs cpu and gpu, tanking
    # performance. Every so often doesn't affect much though
    log_interval: int = 50 


def load_config(path) -> TrainConfig:
    """
    Load a yaml file and convert it to a TrainConfig object.
    Args:
        path: Path to the yaml file
    """
    with open(path) as f:
        data = yaml.safe_load(f)

    if data == None:
        raise ValueError(f"{path} is not a valid path")

    # if any keys in the yaml file aren't recognized
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f"invalid config file {unknown}")

    # unpack data into TrainConfig dataclass
    return TrainConfig(**data)

def save_config(cfg, run_dir: Path | str): 
    """
    Saves a config to a yaml file.
    Args:
        cfg: TrainConfig object to save
        run_dir: the run folder where the config will be saved
    """
    config = dataclasses.asdict(cfg)

    folder_path = Path(run_dir)
    file_path = folder_path / "config.yaml"

    with open(file_path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)
