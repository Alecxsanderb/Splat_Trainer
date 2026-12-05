# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch
import typing

from dataclasses import dataclass

@dataclass(kw_only=True, slots=True)
class FixedSampler:
    index: int
    num_views: int

    def __post_init__(self):
        # verify args
        if not (0 <= self.index < self.num_views):
            raise ValueError(f"index {self.index} must be between 0 and {self.num_views}")


    # iteration arg not used for this class, will be used by a subclass though
    def sample(self, iteration):
        return self.index

    
    def state_dict(self):
        return {"index": self.index}

    def load_state_dict(self, state):

        if state["index"] != self.index:
            raise ValueError(f"state[index] = {state["index"]} and self.index = {self.index}; these should match")
        
        return None


class ShuffledSampler():
    generator: torch.Generator
    num_views: int
    perm: list[int]
    pos: int

    def __init__(self, num_views, generator: torch.Generator):
        if num_views < 1:
            raise ValueError(f"num_views ({num_views}) should be at least 1")
        self.generator = generator
        self.num_views = num_views
        self.perm = torch.randperm(num_views, generator=generator).tolist()
        self.pos = 0

    def sample(self, iteration):
        if self.pos == self.num_views:
            self.perm = torch.randperm(self.num_views, generator=self.generator).tolist()
            self.pos = 0

        index = self.perm[self.pos]
        self.pos += 1

        return index

    def state_dict(self):
        return {
            "perm": list(self.perm),
            "pos": self.pos,
            "generator": self.generator.get_state()
        }

    def load_state_dict(self, state):
        if len(state["perm"]) != self.num_views:
            raise ValueError(f"State[perm] is length {len(state['perm'])} but num_views is length {self.num_views}")

        self.perm = list(state["perm"])
        self.pos = int(state["pos"])
        self.generator.set_state(state["generator"].cpu())
        return None


class Sampler(typing.Protocol):
    def sample(self, iteration: int) -> int: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state) -> None: ...