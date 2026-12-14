import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    width: int = 32
    heads: int = 4
    layers: int = 2
    hidden: int = 64
    max_history: int = 64
    scenarios: int = 3
    profile_dim: int = 4
    interests: int = 4
    retrieval_rank: int = 4
    ranking_rank: int = 8
    experts: int = 4
    top_k: int = 2
    private_experts: bool = True
    negatives: int = 12
    probe_every: int = 2
    decay: float = 0.99
    evidence_cap: float = 100.0
    teacher_temp: float = 0.5
    student_temp: float = 0.1
    kd_max: float = 0.05
    kd_warmup: int = 10
    z_weight: float = 0.001
    batch_size: int = 8
    lr: float = 0.001

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "private_experts":
                if type(value) is not bool:
                    raise ValueError("private_experts must be boolean")
            elif name in {
                "decay",
                "teacher_temp",
                "student_temp",
                "kd_max",
                "z_weight",
                "lr",
                "evidence_cap",
            }:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid {name}")
                if value == 0 and name not in {"kd_max", "z_weight", "decay"}:
                    raise ValueError(f"{name} must be positive")
            else:
                lower = (
                    0
                    if name in {"retrieval_rank", "ranking_rank", "probe_every", "kd_warmup"}
                    else 1
                )
                if type(value) is not int or value < lower:
                    raise ValueError(f"invalid {name}")
        if self.width % self.heads or self.width < 4:
            raise ValueError("width must be at least four and divisible by heads")
        if self.top_k > self.experts or self.decay >= 1:
            raise ValueError("require top_k <= experts and decay < 1")
