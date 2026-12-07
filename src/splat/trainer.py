# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch
import numpy
import time
import math
import argparse
import dataclasses
import csv
import tqdm

from pathlib import Path
from collections import namedtuple

import splat

import splat.config as config
import splat.data.scene as scene
import splat.optim as optim
import splat.data.dataset as dataset

from splat.model import Gaussians
from splat import render
from splat.loss import loss_fn

Setup = namedtuple("Setup", [
        "scene",
        "gaussians",
        "optimizer",
        "xyz_group",
        "xyz_lr_init",
        "xyz_lr_final",
        "sampler",
        "run_dir",
        "generator"
    ])

LOG_FIELDS =  ("iteration", 
        "loss", 
        "l1", 
        "ssim", 
        "n_gaussians", 
        "s_per_it", 
        "n_pairs", 
        "sh_degree", 
        "xyz_lr"
    )


def setup(cfg: config.TrainConfig) -> Setup:
    torch.manual_seed(cfg.seed)
    numpy.random.seed(cfg.seed)

    # for shuffled sampler
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)

    run_folder = Path(splat.__file__).parents[2] / "runs" / cfg.run_name

    if run_folder.exists():
        raise FileExistsError(f"{run_folder} already exists")

    scene_path = Path(splat.__file__).parents[2] / "data" / cfg.scene
    scene_data = scene.load_scene(scene_path, downsample=cfg.downsample, device=cfg.device)

    if cfg.init == "sfm":
        gaussians = Gaussians.from_sfm(scene_data.points3D, scene_data.colors, device=cfg.device)
    elif cfg.init == "random":
        q = torch.tensor([0.01, 0.99], device="cpu", dtype=scene_data.points3D.dtype)

        bounds = torch.quantile(scene_data.points3D.cpu(), q, dim=0)

        gaussians = Gaussians.from_random(
            n=scene_data.points3D.shape[0], 
            bbox_min=bounds[0], 
            bbox_max=bounds[1], 
            seed=cfg.seed,
            device=cfg.device
        )
    else:
        raise ValueError(f"{cfg.init} is not a valid initialization")

    optimizer, xyz_group = optim.build_optimizer(gaussians, cfg, scene_data.extent)

    xyz_lr_init = xyz_group["lr"]
    xyz_lr_final = float(cfg.lr_xyz_final * scene_data.extent)

    if cfg.fixed_view is not None:
        sampler = dataset.FixedSampler(index=cfg.fixed_view, num_views=len(scene_data.views))
    else:
        sampler = dataset.ShuffledSampler(num_views=len(scene_data.views), generator=generator)

    run_folder.mkdir(parents=True, exist_ok=False)
    config.save_config(cfg, run_dir=run_folder)

    return Setup(
        scene=scene_data,
        gaussians=gaussians,
        optimizer=optimizer,
        xyz_group=xyz_group,
        xyz_lr_init=xyz_lr_init,
        xyz_lr_final=xyz_lr_final,
        sampler=sampler,
        run_dir=run_folder,
        generator=generator
    )


def sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()
    elif device == "cpu":
        return
    else:
        raise ValueError(f"{device} not valid")

def log_row(path: Path, row):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if f.tell() == 0:
            writer.writeheader()
            
        writer.writerow(row)


def train_loop(s: Setup, cfg: config.TrainConfig, start_iter=1):
    gaussians: Gaussians = s.gaussians
    optimizer = s.optimizer
    views = s.scene.views
    sampler: dataset.Sampler = s.sampler

    bg = torch.zeros(3, device=cfg.device, dtype=torch.float32)

    start = time.perf_counter()
    running = torch.zeros((), device=cfg.device)
    interval_count = 0

    pbar = tqdm.tqdm(range(start_iter, cfg.iterations + 1), total=cfg.iterations, initial=start_iter - 1)
    for it in pbar:
        s.xyz_group["lr"] = optim.xyz_lr(it, s.xyz_lr_init, s.xyz_lr_final, cfg.lr_xyz_max_steps)

        if it % cfg.sh_interval == 0 and gaussians.SHdegree_active < gaussians.SHdegree_max:
            gaussians.SHdegree_active += 1

        view = views[sampler.sample(it)]

        out = render(
            gaussians=gaussians,
            view=view,
            bg=bg,
            renderer=cfg.renderer,
            K=cfg.K,
            exact=False,
            checkpoint=cfg.checkpoint,
            return_contrib=False
            )

        out.means2d.retain_grad()

        loss, l1, ssim_val = loss_fn(out.image, view.image)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        running += loss.detach()
        interval_count += 1

        # logging block
        if it % cfg.log_interval == 0:
            sync(cfg.device)
            t = time.perf_counter() - start
            mean_loss = (running / interval_count).item()
            s_per_it = t / interval_count
            if not math.isfinite(mean_loss):
                raise ValueError(f"iteration {it} did not have finite loss")
            row = {
                "iteration": it, 
                "loss": mean_loss, 
                "l1": l1.item(), 
                "ssim": ssim_val.item(), 
                "n_gaussians": gaussians.N, 
                "s_per_it": s_per_it, 
                "n_pairs": int(out.n_pairs) if out.n_pairs is not None else None, 
                "sh_degree": gaussians.SHdegree_active, 
                "xyz_lr": s.xyz_group["lr"],
            }
            log_row(s.run_dir / "log.csv", row)
            live_log = ""
            for k, v in row.items():
                live_log += f"{k} {v:.4g} | "
            pbar.write(live_log)
            pbar.set_postfix(loss=mean_loss, N=gaussians.N)

            running = torch.zeros((), device=cfg.device)
            interval_count = 0
            start = time.perf_counter()

        if it % cfg.save_interval == 0:
            save_gaussians(gaussians=gaussians, path=s.run_dir / f"gaussians_{it:05d}.pt")


    return s


def train(cfg: config.TrainConfig):
    start_setup = time.perf_counter()
    print("Begin setup")

    s = setup(cfg)

    end_setup = time.perf_counter()
    print(f"Setup finished in {end_setup - start_setup:.3f} seconds")


    train_loop(s, cfg=cfg)

    gaussians = s.gaussians
    save_gaussians(gaussians=gaussians, path=s.run_dir / "gaussians.pt")
    

def save_gaussians(gaussians: Gaussians, path: Path):
    """
    Save gaussians to file.
    """
    torch.save({"xyz": gaussians.xyz.detach().cpu(),
                    "log_scales": gaussians.log_scales.detach().cpu(),
                    "quats_raw": gaussians.quats_raw.detach().cpu(),
                    "opacity_logits": gaussians.opacity_logits.detach().cpu(),
                    "features_DC": gaussians.features_DC.detach().cpu(),
                    "features_rest": gaussians.features_rest.detach().cpu(),
                    "SHdegree_active": gaussians.SHdegree_active,
                    "SHdegree_max": gaussians.SHdegree_max
                    }, 
                    f=path
                )

def main():
    parser = argparse.ArgumentParser(description="train a splat with config")
    parser.add_argument("--config", type=Path, required=True, help="enter a config yaml file path")
    parser.add_argument("--run-name", type=str, required=False, help="name of the run")

    args = parser.parse_args()
    cfg = config.load_config(args.config)

    if args.run_name is not None:
        cfg = dataclasses.replace(cfg, run_name=args.run_name)

    train(cfg=cfg)

if __name__ == "__main__": 
    main()
