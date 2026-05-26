"""Load DNS channel flow profiles (MKM 1999) as ProfileData for training.

Data source: Moser, Kim & Mansour (1999), "DNS of Turbulent Channel Flow
up to Re_tau=590", Physics of Fluids 11, 943-945.

Three Re_tau values: 178.12 (chan180), 392.24 (chan395), 587.19 (chan590).
All ZPG channel flow (dp/dx balanced by tau_w, no streamwise gradient
in the wall-normal ODE sense — the pressure gradient drives the bulk
flow but C_tau=1, C_p=0 in Duprat coordinates).
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import torch

from codes.neural_ode.training import ProfileData

MKM_TAR_PATH = Path(
    "/home/jianoujiang/Desktop/flow2Dtube/BENCHMARKS/turbulent/"
    "channel_flow/benchmark/mkm_channel_dns.tar.gz"
)

_CHANNELS = {
    180: ("chan180/profiles/chan180.means", 178.12),
    395: ("chan395/profiles/chan395.means", 392.24),
    590: ("chan590/profiles/chan590.means", 587.19),
}


def _parse_means_file(content: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse a MKM .means file.

    Format: 7 columns (y/h, y+, Umean+, dUmean/dy, Wmean, dWmean/dy, Pmean).
    Returns y_plus, U_plus, Re_tau_actual.
    """
    lines = content.strip().split("\n")

    re_tau = None
    for line in lines:
        if "Re_tau" in line or "Re =" in line:
            parts = line.split("=")
            try:
                re_tau = float(parts[-1].strip())
            except ValueError:
                pass

    data_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]
    data = np.array([[float(x) for x in l.split()] for l in data_lines])

    y_plus = data[:, 1]
    U_plus = data[:, 2]
    return y_plus, U_plus, re_tau


def load_mkm_profile(
    Re_tau_nominal: int,
    y_plus_max: float | None = None,
    n_features: int = 3,
    tar_path: Path = MKM_TAR_PATH,
) -> ProfileData:
    """Load a single MKM DNS channel profile as ProfileData.

    Physical reconstruction (delta=1 convention, nu=1e-5):
      u_tau = Re_tau * nu / delta = Re_tau * nu
      tau_w = rho * u_tau^2
      dp/dx = 0 (in the wall-normal ODE sense)

    The channel flow is driven by a mean pressure gradient that
    balances wall shear: dp/dx_bulk = -tau_w / delta. But for the
    wall-normal ODE, dp/dx=0 because C_tau=1, C_p=0 (classical ZPG).
    """
    if Re_tau_nominal not in _CHANNELS:
        raise ValueError(
            f"Re_tau_nominal must be one of {list(_CHANNELS.keys())}, "
            f"got {Re_tau_nominal}"
        )

    member_name, re_tau_actual = _CHANNELS[Re_tau_nominal]

    with tarfile.open(tar_path, "r:gz") as tar:
        f = tar.extractfile(member_name)
        content = f.read().decode()

    y_plus, U_plus, _ = _parse_means_file(content)

    if y_plus_max is not None:
        mask = y_plus <= y_plus_max
        y_plus = y_plus[mask]
        U_plus = U_plus[mask]

    skip_wall = y_plus > 0
    y_plus = y_plus[skip_wall]
    U_plus = U_plus[skip_wall]

    nu = 1e-5
    rho = 1.0
    u_tau = re_tau_actual * nu
    tau_w = rho * u_tau ** 2

    y_phys = y_plus * nu / u_tau
    U_phys = U_plus * u_tau

    features = torch.zeros(n_features, dtype=torch.float64)

    return ProfileData(
        y=torch.tensor(y_phys, dtype=torch.float64),
        U=torch.tensor(U_phys, dtype=torch.float64),
        tau_w=tau_w,
        dp_dx=0.0,
        nu=nu,
        rho=rho,
        features=features,
    )


def load_all_mkm(
    y_plus_max: float | None = None,
    n_features: int = 3,
) -> list[ProfileData]:
    """Load all three MKM DNS channel profiles."""
    return [
        load_mkm_profile(re, y_plus_max=y_plus_max, n_features=n_features)
        for re in [180, 395, 590]
    ]


def load_mixed_dataset(
    n_features: int = 3,
    y_plus_max: float = 300.0,
) -> list[ProfileData]:
    """8-profile mixed dataset: 3 DNS + 5 synthetic.

    Combines real DNS data (attached ZPG) with synthetic profiles
    (APG, separation) for broader regime coverage.
    """
    from codes.neural_ode.synthetic_profiles import make_starter_dataset

    dns = load_all_mkm(y_plus_max=y_plus_max, n_features=n_features)
    synthetic = make_starter_dataset(n_features=n_features)
    return dns + synthetic
