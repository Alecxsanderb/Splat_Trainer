# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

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