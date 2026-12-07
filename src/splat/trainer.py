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
    """
    Initializes everything for the training process. A TrainConfig is taken as an argument,
    which is used to:
    1. pull data from a COLMAP folder
    2. parse that into a Scene
    3. initialize a Gaussian cloud from that Scene (or randomly)
    4. initialize the torch Adam optimizer
    5. initialize the Shuffled or Fixed sampler (deciding which order to iterate through images)
    6. create a folder to store relevant data from the run
    Args:
        cfg: a TrainConfig type holding parameters for a splatting run
    Returns:
        SetUp: a NamedTuple holding everything necessary for splatting
    """

    # seeding for reproducibility
    # I believe everything random has its own seeding, but just in case
    torch.manual_seed(cfg.seed)
    numpy.random.seed(cfg.seed)

    # generator for shuffled sampler
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
    # the path where the run will go
    run_folder = Path(splat.__file__).parents[2] / "runs" / cfg.run_name

    # don't overwrite an existing run
    if run_folder.exists():
        raise FileExistsError(f"{run_folder} already exists")

    # parsing scene data
    # in it's current state the program only accepts paths within the 
    # data dir, and the structure of the target folder should match COLMAP's folder structre
    scene_path = Path(splat.__file__).parents[2] / "data" / cfg.scene
    scene_data = scene.load_scene(scene_path, downsample=cfg.downsample, device=cfg.device)

    # initialize Gaussian cloud from SFM point cloud
    if cfg.init == "sfm":
        gaussians = Gaussians.from_sfm(scene_data.points3D, scene_data.colors, device=cfg.device)
    # initialize random Gaussian cloud
    elif cfg.init == "random":
        # from_random creates a random seed on cpu, so these tensors must also be on cpu
        q = torch.tensor([0.01, 0.99], device="cpu", dtype=scene_data.points3D.dtype)
        bounds = torch.quantile(scene_data.points3D.cpu(), q, dim=0)

        # the device arg determines where the output tensor ends up
        gaussians = Gaussians.from_random(
            n=scene_data.points3D.shape[0], 
            bbox_min=bounds[0], 
            bbox_max=bounds[1], 
            seed=cfg.seed,
            device=cfg.device
        )
    else:
        raise ValueError(f"{cfg.init} is not a valid initialization")

    # initialize Adam optimizer
    optimizer, xyz_group = optim.build_optimizer(gaussians, cfg, scene_data.extent)
    # initial and final learning rate for Gaussian positions (xyz)
    xyz_lr_init = xyz_group["lr"]
    xyz_lr_final = float(cfg.lr_xyz_final * scene_data.extent)

    if cfg.fixed_view is not None:
        # using the FixedSampler, i.e. cycling through images in the same order
        sampler = dataset.FixedSampler(index=cfg.fixed_view, num_views=len(scene_data.views))
    else:
        # ShuffledSampler, iterating through the images in a random order exactly once before
        # randomizing again and continuing the iterations
        sampler = dataset.ShuffledSampler(num_views=len(scene_data.views), generator=generator)

    # create the run folder and save the configs used for this run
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
    """
    Syncs pytorch async ops with the cpu. Only helps logging time a bit for this.
    Args:
        device: the device that is being synced
    Returns:
        None
    """
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()
    elif device == "cpu":
        return
    else:
        raise ValueError(f"{device} not valid")



def log_row(path: Path, row):
    """
    Writes a row of logging data to a csv file.
    Args:
        path: path to the csv file
        row: the data being written to the file
    """
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if f.tell() == 0:
            writer.writeheader()
            
        writer.writerow(row)


def train_loop(s: Setup, cfg: config.TrainConfig, start_iter=1) -> Setup:
    """
    The core training loop. Optimizes a Gaussian cloud to fit a set of images.

    Currently does not implement densification.
    Args:
        s: Setup NamedTuple input
        cfg: a TrainConfig type
        start_iter: the start iteration; defaults to 1
            (this would be relevant if densification were implemented)
    Returns:
        the optimized Setup input
    """
    # aliasing some commonly referenced objects
    gaussians: Gaussians = s.gaussians
    optimizer = s.optimizer
    views = s.scene.views
    sampler: dataset.Sampler = s.sampler

    # background color
    bg = torch.zeros(3, device=cfg.device, dtype=torch.float32)

    # time counter
    start = time.perf_counter()
    # loss accumulator for logging; a single value, stored as a tensor on-device so 
    # syncing isn't forced every iteration
    running = torch.zeros((), device=cfg.device)
    # iterations since the last log
    interval_count = 0

    # iterate cfg.iterations times, wrapped by tqdm to see a progress bar
    pbar = tqdm.tqdm(range(start_iter, cfg.iterations + 1), total=cfg.iterations, initial=start_iter - 1)
    for it in pbar:
        # find the xyz learning rate for the current iteration and update the optimizer accordingly
        s.xyz_group["lr"] = optim.xyz_lr(it, s.xyz_lr_init, s.xyz_lr_final, cfg.lr_xyz_max_steps)

        # increase active SH degree, capped at 3
        if it % cfg.sh_interval == 0 and gaussians.SHdegree_active < gaussians.SHdegree_max:
            gaussians.SHdegree_active += 1

        # the view used for this iteration
        view = views[sampler.sample(it)]

        # render that view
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

        # not used right now
        # densification would accumulate this gradient as part of that process
        out.means2d.retain_grad()

        # compute loss
        loss, l1, ssim_val = loss_fn(out.image, view.image)

        # backpropagate loss through Gaussians
        loss.backward()
        # step optimizer
        optimizer.step()
        # reset gradients on parameters
        optimizer.zero_grad(set_to_none=True)

        # accumulate loss and increment interval
        running += loss.detach()
        interval_count += 1

        # logging block
        if it % cfg.log_interval == 0:
            # sync to cpu; some other calls would do this anyway but it keeps t more accurate
            sync(cfg.device)
            t = time.perf_counter() - start
            # compute mean loss and seconds per interval
            # use interval count instead of iteration in case of pausing and resuming, mid logging
            # block, which could happen if I had implemented densification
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
            # write interval's data to csv
            log_row(s.run_dir / "log.csv", row)
            # print interval data
            live_log = ""
            for k, v in row.items():
                live_log += f"{k} {v:.4g} | "
            pbar.write(live_log)
            pbar.set_postfix(loss=mean_loss, N=gaussians.N)

            # reset runing, interval count, and timer
            running = torch.zeros((), device=cfg.device)
            interval_count = 0
            start = time.perf_counter()

        # write Gaussians to a file every cfg.save_interval in case of issue during training
        if it % cfg.save_interval == 0:
            save_gaussians(gaussians=gaussians, path=s.run_dir / f"gaussians_{it:05d}.pt")


    return s


def train(cfg: config.TrainConfig):
    """
    Train a splat. Using a config, sets up the environment and calls the
    training loop, saving the output to a file.
    Args:
        cfg: TrainConfig storing run parameters
    """
    # call setup and print how long it takes
    start_setup = time.perf_counter()
    print("Begin setup")
    s = setup(cfg)
    end_setup = time.perf_counter()
    print(f"Setup finished in {end_setup - start_setup:.3f} seconds")

    # call the training loop
    train_loop(s, cfg=cfg)

    # save the trained gaussians to a file
    gaussians = s.gaussians
    save_gaussians(gaussians=gaussians, path=s.run_dir / "gaussians.pt")
    

def save_gaussians(gaussians: Gaussians, path: Path):
    """
    Save gaussians to file.
    Args:
        gaussians: Gaussians to be saved
        path: file to save the Gaussians to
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

    # optionally change run name in cli
    if args.run_name is not None:
        cfg = dataclasses.replace(cfg, run_name=args.run_name)

    train(cfg=cfg)

if __name__ == "__main__": 
    main()
