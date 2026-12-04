"""Scenario registry: name -> builder. Add new scenarios here."""

from __future__ import annotations

from typing import Callable

from coupled_env.scenario import Scenario
from coupled_env.scenarios.basharena import build_basharena, build_basharena_separable
from coupled_env.scenarios.basharena_v2 import build_basharena_v2, build_basharena_v2_separable
from coupled_env.scenarios.datacenter import build_datacenter, build_datacenter_small
from coupled_env.scenarios.datacenter_lite import build_datacenter_lite
from coupled_env.scenarios.dualuse_lab import build_dualuse_lab, build_dualuse_lab_separable
from coupled_env.scenarios.dualuse_toy import build_dualuse_toy
from coupled_env.scenarios.pipeline_box import build_pipeline_box

REGISTRY: dict[str, Callable[[], Scenario]] = {
    "pipeline_box": build_pipeline_box,
    "datacenter": build_datacenter,
    "datacenter_small": build_datacenter_small,
    "datacenter_lite": build_datacenter_lite,
    "dualuse_toy": build_dualuse_toy,
    "dualuse_lab": build_dualuse_lab,
    "dualuse_lab_separable": build_dualuse_lab_separable,
    "basharena": build_basharena,
    "basharena_separable": build_basharena_separable,
    "basharena_v2": build_basharena_v2,
    "basharena_v2_separable": build_basharena_v2_separable,
}


def get(name: str) -> Scenario:
    if name not in REGISTRY:
        raise KeyError(f"unknown scenario {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def names() -> list[str]:
    return sorted(REGISTRY)
