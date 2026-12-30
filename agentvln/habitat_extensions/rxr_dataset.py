"""RxR-VLN-CE dataset registration for habitat-lab >= 0.3.

Ported from the VLN-CE repo (habitat_extensions/task.py), which targets the
habitat-lab 0.1.x config API (uppercase keys, `habitat.config.Config`).
This version reads the lowercase DictConfig keys used by habitat-lab 0.3.x.
"""

import gzip
import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Union

import attr

from habitat.core.dataset import Dataset
from habitat.core.registry import registry
from habitat.core.utils import not_none_validator
from habitat.config.default_structured_configs import DatasetConfig
from habitat.tasks.nav.nav import NavigationGoal
from habitat.tasks.vln.vln import VLNEpisode
from hydra.core.config_store import ConfigStore

if TYPE_CHECKING:
    from omegaconf import DictConfig

DEFAULT_SCENE_PATH_PREFIX = "data/scene_datasets/"
ALL_SCENES_MASK = "*"
ALL_LANGUAGES_MASK = "*"
ALL_ROLES_MASK = "*"


@dataclass
class RxRDatasetConfig(DatasetConfig):
    """DatasetConfig extended with the RxR role/language filters."""

    roles: List[str] = field(default_factory=lambda: [ALL_ROLES_MASK])
    languages: List[str] = field(default_factory=lambda: [ALL_LANGUAGES_MASK])


ConfigStore.instance().store(
    group="habitat/dataset", name="rxr_config_schema", node=RxRDatasetConfig
)


@attr.s(auto_attribs=True)
class ExtendedInstructionData:
    instruction_text: str = attr.ib(default=None, validator=not_none_validator)
    instruction_id: Optional[str] = attr.ib(default=None)
    language: Optional[str] = attr.ib(default=None)
    annotator_id: Optional[str] = attr.ib(default=None)
    edit_distance: Optional[float] = attr.ib(default=None)
    timed_instruction: Optional[List[Dict[str, Union[float, str]]]] = attr.ib(
        default=None
    )
    instruction_tokens: Optional[List[str]] = attr.ib(default=None)
    split: Optional[str] = attr.ib(default=None)


@attr.s(auto_attribs=True, kw_only=True)
class RxRVLNEpisode(VLNEpisode):
    instruction: ExtendedInstructionData = attr.ib(
        default=None, validator=not_none_validator
    )


@registry.register_dataset(name="RxR-VLN-CE-v1")
class RxRVLNCEDatasetV1(Dataset):
    """Loads the RxR VLN-CE dataset (guide/follower roles, multilingual)."""

    episodes: List[VLNEpisode]
    annotation_roles: List[str] = ["guide", "follower"]
    languages: List[str] = ["en-US", "en-IN", "hi-IN", "te-IN"]

    def __init__(self, config: Optional["DictConfig"] = None) -> None:
        self.episodes = []
        self.config = config

        if config is None:
            return

        for role in self.extract_roles_from_config(config):
            with gzip.open(
                config.data_path.format(split=config.split, role=role), "rt"
            ) as f:
                self.from_json(f.read(), scenes_dir=config.scenes_dir)

        self.episodes = list(
            filter(self.build_content_scenes_filter(config), self.episodes)
        )

        languages = list(config.get("languages", [ALL_LANGUAGES_MASK]))
        if ALL_LANGUAGES_MASK not in languages:
            languages_to_load = set(languages)
            self.episodes = [
                episode
                for episode in self.episodes
                if episode.instruction.language in languages_to_load
            ]

    def from_json(
        self, json_str: str, scenes_dir: Optional[str] = None
    ) -> None:
        deserialized = json.loads(json_str)

        for episode in deserialized["episodes"]:
            episode["episode_id"] = str(episode["episode_id"])
            episode["trajectory_id"] = str(episode["trajectory_id"])

            episode = RxRVLNEpisode(**episode)

            if scenes_dir is not None:
                if episode.scene_id.startswith(DEFAULT_SCENE_PATH_PREFIX):
                    episode.scene_id = episode.scene_id[
                        len(DEFAULT_SCENE_PATH_PREFIX) :
                    ]
                episode.scene_id = os.path.join(scenes_dir, episode.scene_id)

            episode.instruction = ExtendedInstructionData(**episode.instruction)
            if self.config is not None:
                episode.instruction.split = self.config.split
            if episode.goals is not None:
                for g_index, goal in enumerate(episode.goals):
                    episode.goals[g_index] = NavigationGoal(**goal)
            self.episodes.append(episode)

    @classmethod
    def extract_roles_from_config(cls, config: "DictConfig") -> List[str]:
        roles = list(config.get("roles", [ALL_ROLES_MASK]))
        if ALL_ROLES_MASK in roles:
            return cls.annotation_roles
        assert set(roles).issubset(set(cls.annotation_roles))
        return roles

    @classmethod
    def check_config_paths_exist(cls, config: "DictConfig") -> bool:
        return all(
            os.path.exists(
                config.data_path.format(split=config.split, role=role)
            )
            for role in cls.extract_roles_from_config(config)
        ) and os.path.exists(config.scenes_dir)
