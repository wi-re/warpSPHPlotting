"""Read the saved particle snapshots used by the notebook and replay checks."""

import numpy as np
import torch
from warpSPHCore import DomainDescription, ParticleState

from _artifacts import recording_paths


def snapshot_domain(data):
    return DomainDescription(
        torch.from_numpy(data["domain_min"].copy()),
        torch.from_numpy(data["domain_max"].copy()),
        torch.from_numpy(data["periodic"].copy()),
        2,
    )


def load_snapshot(path):
    with np.load(path) as data:
        particles = ParticleState(
            **{
                name: torch.from_numpy(data[name].copy())
                for name in ("positions", "supports", "masses", "densities", "kinds")
            }
        )
        velocity = torch.from_numpy(data["velocities"].copy())
        return particles, snapshot_domain(data), velocity


def sod_viewport(domain):
    """Keep the reference viewport wide enough to show Sod's sparse edges."""
    center = (domain.min + domain.max) / 2
    half = (domain.max - domain.min) * 3.75
    return DomainDescription(center - half, center + half, domain.periodic, 2)


def load_frame(root, case, frame):
    paths = recording_paths(case, root=root)
    if not paths:
        raise FileNotFoundError(
            f"Missing {case} frontend recording; run examples/regenerate_frontends.py --cases {case}"
        )
    particles, domain, velocity = load_snapshot(paths[frame])
    return particles, sod_viewport(domain) if case == "sod" else domain, velocity
