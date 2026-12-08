import abc
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class GroundResult:
    done: bool
    status: str = ""
    env_action: Any = None
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.done and self.status.startswith("Failed")

    @property
    def succeeded(self) -> bool:
        return self.done and self.status.startswith("Succeeded")


class EnvConnector(abc.ABC):
    num_agents: int = 1
    horizon: int = 1000
    name: str = "base"

    @abc.abstractmethod
    def reset(self) -> Any:
        raise NotImplementedError

    @abc.abstractmethod
    def tick(self, pending_ops: Dict[int, Optional[Tuple]]) -> Dict[int, GroundResult]:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def timestep(self) -> int:
        raise NotImplementedError

    @abc.abstractmethod
    def is_done(self) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def featurize(self, agent_idx: int) -> Any:
        raise NotImplementedError

    @abc.abstractmethod
    def observation_spec(self) -> Dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def action_spec(self) -> Dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def episode_score(self) -> float:
        raise NotImplementedError

    def is_success(self) -> bool:
        return self.episode_score() > 0

    def render_ascii(self, agent_idx: int = 0) -> str:
        return ""

    def env_legend(self) -> str:
        return ""

    def allowed_operators(self):
        return []

    def analyze_result(self, result_path: str):
        return None

    def close(self) -> None:
        return None

    def state_snapshot(self, agent_idx: int = 0) -> Dict[str, Any]:
        return {}
