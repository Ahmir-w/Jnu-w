import time
import hashlib
from typing import NamedTuple


class MLPMPosition(NamedTuple):
    target_id: int
    sequence: tuple
    index: int


class EnhancedMemoryUnit:

    def __init__(self, key, target, timestamp, scene_tag, weight=1.0,
                 energy_cost=0.0, privacy_score=0.0, difficulty=0.0, mlpm_position=None):
        self.key = key
        self.target = target
        self.timestamp = timestamp
        self.scene_tag = scene_tag
        self.weight = weight
        self.energy_cost = energy_cost
        self.privacy_score = privacy_score
        self.difficulty = difficulty
        self.mlpm_position = mlpm_position
        self.target_id = mlpm_position.target_id if mlpm_position else None
        self.retrieval_freq = 0
        self.recent = 0.
        self.last_hit = time.time()
        self.mastery_score = 0.0
        self.hash_key = hashlib.sha256(self.key.tobytes()).hexdigest()


    def get_hash_key(self):
        return self.hash_key


class DynamicMemoryBank:

    def __init__(self, max_size=5000):
        self.units = []
        self.max_size = max_size
        self.current_subset_indices = set()
        self.current_subset_health = {
            "diversity": 0.0,
            "avg_weight": 0.0,
            "avg_age": 0.0
        }


    def add_unit(self, unit):
        if len(self.units) < self.max_size:
            self.units.append(unit)
        else:
            min_idx = min(range(len(self.units)), key=lambda i: self.units[i].weight)
            self.units[min_idx] = unit


    def get_subset_units(self):
        return [self.units[i] for i in self.current_subset_indices if i < len(self.units)]
