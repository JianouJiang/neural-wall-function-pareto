"""Unified data loader for NPZ wall_profiles datasets.

Reads the standardized NPZ format produced by other paper-factory projects
and converts each station to a ProfileData object for Neural ODE training.

NPZ format (per file):
  x:            (n_stations,) streamwise positions
  y:            (n_stations, n_points) wall-normal positions [m]
  U:            (n_stations, n_points) streamwise velocity [m/s]
  V:            (n_stations, n_points) wall-normal velocity [m/s]
  tau_w:        (n_stations,) wall shear stress [Pa]
  u_tau:        (n_stations,) friction velocity [m/s]
  Re_tau:       (n_stations,) friction Reynolds number
  dp_dx:        (n_stations,) pressure gradient [Pa/m]
  nu:           (n_stations,) kinematic viscosity [m^2/s]
  is_separated: (n_stations,) boolean
  n_points:     (n_stations,) valid point count per station
  geometry:     string identifier
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from codes.neural_ode.training import ProfileData

_DEFAULT_UWF = (
    "/home/jianoujiang/Desktop/paper-factory/projects/"
    "universal_wall_function/codes/results"
)
_DEFAULT_EWO = (
    "/home/jianoujiang/Desktop/paper-factory/projects/"
    "elliptic_wall_operator/codes/results"
)
_CLOUD_UWF = "/workspace/dns_data/uwf"
_CLOUD_EWO = "/workspace/dns_data/ewo"

# Env override > cloud path > local default. Lets the same data_loader
# work locally and on RunPod without changing user code.
import os as _os  # noqa: E402

DATA_ROOT_UWF = Path(
    _os.environ.get("DNS_DATA_ROOT_UWF")
    or (_CLOUD_UWF if Path(_CLOUD_UWF).exists() else _DEFAULT_UWF)
)
DATA_ROOT_EWO = Path(
    _os.environ.get("DNS_DATA_ROOT_EWO")
    or (_CLOUD_EWO if Path(_CLOUD_EWO).exists() else _DEFAULT_EWO)
)

N_FEATURES: int = 6
N_FEATURES_OI: int = 5
N_FEATURES_SC: int = 7
N_FEATURES_AUG: int = 8

GEOMETRY_TO_ID: dict[str, int] = {
    "channel_dns": 0,
    "pipe_dns": 1,
    "couette_dns": 2,
    "periodic_hills": 3,
    "bfs_dns": 4,
    "nasa_hump": 5,
    "tbl_zpg": 6,
    "tbl_apg": 7,
    "separation_bubble": 8,
    "periodic_hills_infamily": 3,
    "periodic_hills_param": 3,
    "unknown": 0,
}
N_GEOMETRIES: int = 9


def _displacement_thickness(y: np.ndarray, U: np.ndarray) -> float:
    """Compute displacement thickness delta* from a velocity profile."""
    U_abs = np.abs(U)
    U_e = np.max(U_abs)
    if U_e < 1e-30:
        return 0.1
    integrand = 1.0 - U_abs / U_e
    integrand = np.clip(integrand, 0.0, 1.0)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(_trapz(integrand, y))


def _momentum_thickness(y: np.ndarray, U: np.ndarray) -> float:
    """Compute momentum thickness theta from a velocity profile."""
    U_abs = np.abs(U)
    U_e = np.max(U_abs)
    if U_e < 1e-30:
        return 0.01
    u_ratio = U_abs / U_e
    integrand = u_ratio * (1.0 - u_ratio)
    integrand = np.clip(integrand, 0.0, 0.25)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    return max(float(_trapz(integrand, y)), 1e-12)


def build_features(
    tau_w: float,
    dp_dx: float,
    nu: float,
    Re_tau: float,
    u_tau: float,
    V: np.ndarray,
    U: np.ndarray,
    is_separated: bool,
    y: np.ndarray | None = None,
    d2p_dx2: float | None = None,
) -> Tensor:
    """Build the feature vector phi (6 or 7 features).

    phi = [
      log(Re_tau + 1),            # turbulence maturity
      p_plus,                     # dimensionless pressure gradient
      beta_clauser,               # Clauser APG strength
      C_p_frac,                   # relative pressure-gradient strength
      sign_tau_w,                 # continuous wall shear stress sign
      V_max_ratio,                # non-equilibrium indicator
      (d2p_dx2_plus),             # streamwise PG derivative (optional 7th)
    ]
    """
    rho = _recover_rho(tau_w, u_tau, nu)

    u_tau_abs = max(abs(u_tau), 1e-30)
    p_plus = dp_dx * nu / (rho * u_tau_abs ** 3) if u_tau_abs > 1e-20 else 0.0

    u_p_cubed = nu * abs(dp_dx) / rho
    u_p = math.copysign(u_p_cubed ** (1.0 / 3.0), 1.0) if u_p_cubed > 0 else 0.0
    u_tau_p_cubed = u_tau ** 3 + u_p ** 3
    u_tau_p = math.copysign(abs(u_tau_p_cubed) ** (1.0 / 3.0), u_tau_p_cubed) if u_tau_p_cubed != 0 else 1e-30

    C_tau = (u_tau / u_tau_p) ** 2 * (1.0 if u_tau >= 0 else -1.0) if abs(u_tau_p) > 1e-30 else 0.0
    C_p = (u_p / u_tau_p) ** 3 if abs(u_tau_p) > 1e-30 else 0.0
    denom = abs(C_tau) + abs(C_p) + 1e-10
    C_p_frac = C_p / denom

    if y is not None:
        delta_star = max(_displacement_thickness(y, U), 1e-12)
    else:
        delta_star = 0.1
    beta_clauser = abs(dp_dx) * delta_star / max(abs(tau_w), 1e-12)
    sign_tau_w = math.tanh(tau_w / (abs(tau_w) + 1e-10))

    U_valid = U[np.isfinite(U)]
    V_valid = V[np.isfinite(V)]
    U_max = np.max(np.abs(U_valid)) if len(U_valid) > 0 else 1e-30
    V_max = np.max(np.abs(V_valid)) if len(V_valid) > 0 else 0.0
    V_max_ratio = V_max / max(U_max, 1e-30)

    features_list = [
        math.log(max(Re_tau, 1e-6) + 1.0),
        float(np.clip(p_plus, -100.0, 100.0)),
        float(np.clip(beta_clauser, 0.0, 100.0)),
        float(np.clip(C_p_frac, -1.0, 1.0)),
        sign_tau_w,
        float(np.clip(V_max_ratio, 0.0, 10.0)),
    ]

    if d2p_dx2 is not None:
        u_tau_ref = max(abs(u_tau), 1e-3)
        rho_local = _recover_rho(tau_w, u_tau, nu)
        d2p_dx2_plus = d2p_dx2 * nu ** 2 / (rho_local * u_tau_ref ** 4)
        features_list.append(float(np.clip(d2p_dx2_plus, -50.0, 50.0)))

    phi = torch.tensor(features_list, dtype=torch.float64)
    return phi


def build_features_ode_intrinsic(
    tau_w: float,
    dp_dx: float,
    nu: float,
    Re_tau: float,
    u_tau: float,
    is_separated: bool,
) -> Tensor:
    """Build the ODE-intrinsic feature vector (5 features).

    Uses only quantities that appear directly in the Duprat-scaled ODE
    source term S*(y*) = C_tau + C_p * y*, plus Re_tau for viscous scaling.
    No boundary-layer integral quantities (delta*, theta) or geometry-specific
    quantities (V_max) are used.

    phi_OI = [
      log(Re_tau + 1),   # turbulence maturity
      C_tau,             # wall-shear ODE source coefficient
      C_p,               # pressure-gradient ODE source coefficient
      p_plus_reg,        # log-scaled pressure gradient (Duprat hybrid velocity)
      sign_tau_w,        # continuous wall shear sign
    ]
    """
    rho = _recover_rho(tau_w, u_tau, nu)

    u_p_cubed = nu * abs(dp_dx) / rho
    u_p = math.copysign(u_p_cubed ** (1.0 / 3.0), 1.0) if u_p_cubed > 0 else 0.0
    u_tau_p_cubed = u_tau ** 3 + u_p ** 3
    u_tau_p = (
        math.copysign(abs(u_tau_p_cubed) ** (1.0 / 3.0), u_tau_p_cubed)
        if u_tau_p_cubed != 0
        else 1e-30
    )

    C_tau = (
        (u_tau / u_tau_p) ** 2 * (1.0 if u_tau >= 0 else -1.0)
        if abs(u_tau_p) > 1e-30
        else 0.0
    )
    C_p = (u_p / u_tau_p) ** 3 if abs(u_tau_p) > 1e-30 else 0.0

    # p_plus_reg: log-scaled pressure gradient using Duprat hybrid velocity
    # Avoids singularity at separation (u_tau → 0) by using u_tau_p in denominator
    p_plus_raw = dp_dx * nu / (rho * abs(u_tau_p) ** 3) if abs(u_tau_p) > 1e-20 else 0.0
    p_plus_reg = math.copysign(math.log1p(abs(p_plus_raw)), dp_dx)

    sign_tau_w = math.tanh(tau_w / (abs(tau_w) + 1e-10))

    phi = torch.tensor(
        [
            math.log(max(Re_tau, 1e-6) + 1.0),
            float(np.clip(C_tau, -1.0, 1.0)),
            float(np.clip(C_p, 0.0, 1.0)),
            float(p_plus_reg),
            sign_tau_w,
        ],
        dtype=torch.float64,
    )
    return phi


def build_features_source_coeff(
    tau_w: float,
    dp_dx: float,
    nu: float,
    Re_tau: float,
    u_tau: float,
    V: np.ndarray,
    U: np.ndarray,
    is_separated: bool,
) -> Tensor:
    """Build the source-coefficient feature vector (6 features).

    Replaces the 3 degenerate standard features (p+, beta_C, C_p_frac)
    with Lipschitz-continuous source coefficients (p+_reg, C_p, C_tau).
    Keeps log(Re_tau+1), sign_tau_w, V_max_ratio unchanged.

    phi_SC = [
      log(Re_tau + 1),   # turbulence maturity
      p_plus_reg,        # regularised pressure gradient (log-scaled, Duprat denominator)
      C_p,               # pressure-gradient source coefficient (gate driver)
      C_tau,             # wall-shear source coefficient
      sign_tau_w,        # continuous wall shear sign
      V_max_ratio,       # non-equilibrium indicator
    ]

    Key properties at separation (tau_w -> 0):
      - C_tau -> 0 smoothly (vs beta_C -> infinity)
      - C_p -> 1 smoothly (vs C_p_frac -> sign(C_p), binary)
      - p+_reg = sign(dp/dx)*log(1+|p+_raw|) remains finite (vs p+ -> infinity)
    """
    rho = _recover_rho(tau_w, u_tau, nu)

    u_p_cubed = nu * abs(dp_dx) / rho
    u_p = math.copysign(u_p_cubed ** (1.0 / 3.0), 1.0) if u_p_cubed > 0 else 0.0
    u_tau_p_cubed = u_tau ** 3 + u_p ** 3
    u_tau_p = (
        math.copysign(abs(u_tau_p_cubed) ** (1.0 / 3.0), u_tau_p_cubed)
        if u_tau_p_cubed != 0
        else 1e-30
    )

    C_tau = (
        (u_tau / u_tau_p) ** 2 * (1.0 if u_tau >= 0 else -1.0)
        if abs(u_tau_p) > 1e-30
        else 0.0
    )
    C_p = (u_p / u_tau_p) ** 3 if abs(u_tau_p) > 1e-30 else 0.0

    p_plus_raw = dp_dx * nu / (rho * abs(u_tau_p) ** 3) if abs(u_tau_p) > 1e-20 else 0.0
    p_plus_reg = math.copysign(math.log1p(abs(p_plus_raw)), dp_dx)

    sign_tau_w = math.tanh(tau_w / (abs(tau_w) + 1e-10))

    U_valid = U[np.isfinite(U)]
    V_valid = V[np.isfinite(V)]
    U_max = np.max(np.abs(U_valid)) if len(U_valid) > 0 else 1e-30
    V_max = np.max(np.abs(V_valid)) if len(V_valid) > 0 else 0.0
    V_max_ratio = V_max / max(U_max, 1e-30)

    phi = torch.tensor(
        [
            math.log(max(Re_tau, 1e-6) + 1.0),
            float(p_plus_reg),
            float(np.clip(C_p, 0.0, 1.0)),
            float(np.clip(C_tau, -1.0, 1.0)),
            sign_tau_w,
            float(np.clip(V_max_ratio, 0.0, 10.0)),
        ],
        dtype=torch.float64,
    )
    return phi


def build_features_source_coeff_augmented(
    tau_w: float,
    dp_dx: float,
    nu: float,
    Re_tau: float,
    u_tau: float,
    V: np.ndarray,
    U: np.ndarray,
    is_separated: bool,
    y: np.ndarray | None = None,
) -> Tensor:
    """Build the augmented feature vector: standard 6 + C_tau + C_p (8 features).

    Control experiment: adds source coefficients to the standard features
    without removing the degenerate ones, to isolate the effect of
    feature substitution vs. feature addition.
    """
    base = build_features(
        tau_w, dp_dx, nu, Re_tau, u_tau, V, U, is_separated, y=y,
    )

    rho = _recover_rho(tau_w, u_tau, nu)
    u_p_cubed = nu * abs(dp_dx) / rho
    u_p = math.copysign(u_p_cubed ** (1.0 / 3.0), 1.0) if u_p_cubed > 0 else 0.0
    u_tau_p_cubed = u_tau ** 3 + u_p ** 3
    u_tau_p = (
        math.copysign(abs(u_tau_p_cubed) ** (1.0 / 3.0), u_tau_p_cubed)
        if u_tau_p_cubed != 0
        else 1e-30
    )
    C_tau = (
        (u_tau / u_tau_p) ** 2 * (1.0 if u_tau >= 0 else -1.0)
        if abs(u_tau_p) > 1e-30
        else 0.0
    )
    C_p = (u_p / u_tau_p) ** 3 if abs(u_tau_p) > 1e-30 else 0.0

    aug = torch.tensor(
        [float(np.clip(C_tau, -1.0, 1.0)), float(np.clip(C_p, 0.0, 1.0))],
        dtype=torch.float64,
    )
    return torch.cat([base, aug])


N_FEATURES_SRC: int = 6
N_FEATURES_SRC_AUG: int = 8


def build_features_augmented(
    tau_w: float,
    dp_dx: float,
    nu: float,
    Re_tau: float,
    u_tau: float,
    V: np.ndarray,
    U: np.ndarray,
    is_separated: bool,
    y: np.ndarray,
) -> Tensor:
    """Build the 8-feature augmented vector (base 6 + H + Re_theta).

    phi_aug = [log(Re_tau+1), p+, beta_C, C_p_frac, sign_tau_w, V_max_ratio,
               log(H), log(Re_theta+1)]
    """
    base = build_features(
        tau_w, dp_dx, nu, Re_tau, u_tau, V, U, is_separated, y=y,
    )
    delta_star = max(_displacement_thickness(y, U), 1e-12)
    theta = _momentum_thickness(y, U)
    H = np.clip(delta_star / theta, 1.0, 10.0)
    U_e = max(float(np.max(np.abs(U))), 1e-30)
    Re_theta = np.clip(U_e * theta / nu, 0.0, 50000.0)
    aug = torch.tensor(
        [math.log(H), math.log(Re_theta + 1.0)],
        dtype=torch.float64,
    )
    return torch.cat([base, aug])


def _recover_rho(tau_w: float, u_tau: float, nu: float) -> float:
    """Recover density from tau_w = rho * u_tau^2."""
    if abs(u_tau) > 1e-20:
        return abs(tau_w) / (u_tau ** 2)
    return 1.0


def _load_npz_profiles(
    npz_path: Path,
    y_plus_max: float = 300.0,
    min_points: int = 5,
    geometry_key: str = "unknown",
    streamwise_context: bool = False,
    augmented_features: bool = False,
    ode_intrinsic_features: bool = False,
    source_coeff_features: bool = False,
    source_coeff_augmented: bool = False,
) -> list[ProfileData]:
    """Load all station profiles from a single NPZ file."""
    d = np.load(npz_path, allow_pickle=True)
    n_stations = d["x"].shape[0]
    profiles = []

    d2p_dx2_arr: np.ndarray | None = None
    if streamwise_context:
        x_arr = d["x"].astype(np.float64)
        dp_dx_arr = d["dp_dx"].astype(np.float64)
        if len(x_arr) > 1:
            d2p_dx2_arr = np.gradient(dp_dx_arr, x_arr)
        else:
            d2p_dx2_arr = np.zeros(1, dtype=np.float64)

    for i in range(n_stations):
        n_pts = int(d["n_points"][i])
        y_i = d["y"][i, :n_pts].astype(np.float64)
        U_i = d["U"][i, :n_pts].astype(np.float64)
        V_i = d["V"][i, :n_pts].astype(np.float64)
        tau_w_i = float(d["tau_w"][i])
        u_tau_i = float(d["u_tau"][i])
        Re_tau_i = float(d["Re_tau"][i])
        dp_dx_i = float(d["dp_dx"][i])
        nu_i = float(d["nu"][i])
        is_sep_i = bool(d["is_separated"][i])

        mask_finite = np.isfinite(y_i) & np.isfinite(U_i)
        y_i = y_i[mask_finite]
        U_i = U_i[mask_finite]
        V_i_clean = V_i[mask_finite] if len(V_i) == len(mask_finite) else V_i[:len(y_i)]

        mask_positive = y_i > 0
        y_i = y_i[mask_positive]
        U_i = U_i[mask_positive]
        V_i_clean = V_i_clean[mask_positive] if len(V_i_clean) == len(mask_positive) else V_i_clean

        if y_plus_max is not None and abs(u_tau_i) > 1e-20:
            y_plus_local = y_i * abs(u_tau_i) / nu_i
            mask_yp = y_plus_local <= y_plus_max
            y_i = y_i[mask_yp]
            U_i = U_i[mask_yp]
            V_i_clean = V_i_clean[mask_yp] if len(V_i_clean) == len(mask_yp) else V_i_clean

        if len(y_i) < min_points:
            continue

        rho_i = _recover_rho(tau_w_i, u_tau_i, nu_i)

        d2p_dx2_i = float(d2p_dx2_arr[i]) if d2p_dx2_arr is not None else None

        if source_coeff_features:
            features = build_features_source_coeff(
                tau_w_i, dp_dx_i, nu_i, Re_tau_i, u_tau_i,
                V_i_clean, U_i, is_sep_i,
            )
        elif source_coeff_augmented:
            features = build_features_source_coeff_augmented(
                tau_w_i, dp_dx_i, nu_i, Re_tau_i, u_tau_i,
                V_i_clean, U_i, is_sep_i, y=y_i,
            )
        elif ode_intrinsic_features:
            features = build_features_ode_intrinsic(
                tau_w_i, dp_dx_i, nu_i, Re_tau_i, u_tau_i, is_sep_i,
            )
        elif augmented_features:
            features = build_features_augmented(
                tau_w_i, dp_dx_i, nu_i, Re_tau_i, u_tau_i,
                V_i_clean, U_i, is_sep_i, y=y_i,
            )
        else:
            features = build_features(
                tau_w_i, dp_dx_i, nu_i, Re_tau_i, u_tau_i,
                V_i_clean, U_i, is_sep_i, y=y_i, d2p_dx2=d2p_dx2_i,
            )

        profiles.append(ProfileData(
            y=torch.tensor(y_i, dtype=torch.float64),
            U=torch.tensor(U_i, dtype=torch.float64),
            tau_w=tau_w_i,
            dp_dx=dp_dx_i,
            nu=nu_i,
            rho=rho_i,
            features=features,
            geometry_key=geometry_key,
            geometry_id=GEOMETRY_TO_ID.get(geometry_key, 0),
        ))

    return profiles


TRAINING_SETS: dict[str, list[Path]] = {
    "channel_dns": [
        DATA_ROOT_UWF / "channel_Re180_wall_profiles.npz",
        DATA_ROOT_UWF / "channel_Re395_wall_profiles.npz",
        DATA_ROOT_UWF / "channel_Re550_wall_profiles.npz",
        DATA_ROOT_UWF / "channel_Re1000_wall_profiles.npz",
        DATA_ROOT_UWF / "channel_Re2000_wall_profiles.npz",
        DATA_ROOT_UWF / "channel_Re5200_wall_profiles.npz",
    ],
    "pipe_dns": [
        DATA_ROOT_UWF / "pipe_Re180_wall_profiles.npz",
        DATA_ROOT_UWF / "pipe_Re360_wall_profiles.npz",
        DATA_ROOT_UWF / "pipe_Re550_wall_profiles.npz",
        DATA_ROOT_UWF / "pipe_Re1000_wall_profiles.npz",
    ],
    "couette_dns": [
        DATA_ROOT_UWF / "couette_Re93_wall_profiles.npz",
        DATA_ROOT_UWF / "couette_Re220_wall_profiles.npz",
        DATA_ROOT_UWF / "couette_Re500_wall_profiles.npz",
    ],
    "periodic_hills": [
        DATA_ROOT_UWF / "periodic_hills_case_1p0_wall_profiles.npz",
    ],
    "bfs_dns": [
        DATA_ROOT_UWF / "bfs_Re13700_wall_profiles.npz",
    ],
    "nasa_hump": [
        DATA_ROOT_UWF / "nasa_hump_Re936000_wall_profiles.npz",
    ],
    "tbl_zpg": [
        DATA_ROOT_UWF / "tbl_Re670_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re1000_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re1410_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re2000_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re2540_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re3030_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re3270_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re3630_wall_profiles.npz",
        DATA_ROOT_UWF / "tbl_Re4060_wall_profiles.npz",
    ],
    "tbl_apg": [
        DATA_ROOT_UWF / "apg_tbl_kth_b1n_wall_profiles.npz",
        DATA_ROOT_UWF / "apg_tbl_kth_b2n_wall_profiles.npz",
        DATA_ROOT_UWF / "apg_tbl_kth_m13n_wall_profiles.npz",
        DATA_ROOT_UWF / "apg_tbl_kth_m16n_wall_profiles.npz",
        DATA_ROOT_UWF / "apg_tbl_kth_m18n_wall_profiles.npz",
    ],
}

TRAINING_SETS_HRCE: dict[str, list[Path]] = {
    **TRAINING_SETS,
    "periodic_hills_tmr": [
        DATA_ROOT_EWO / "periodic_hills_tmr_Re10595_les_wall_profiles.npz",
    ],
    "separation_bubble_train": [
        DATA_ROOT_UWF / "separation_bubble_caseC_wall_profiles.npz",
    ],
}

HOLDOUT_SETS: dict[str, list[Path]] = {
    "separation_bubble": [
        DATA_ROOT_UWF / "separation_bubble_caseC_wall_profiles.npz",
        DATA_ROOT_EWO / "separation_bubble_caseB_wall_profiles.npz",
        DATA_ROOT_EWO / "separation_bubble_caseE_wall_profiles.npz",
    ],
    "periodic_hills_infamily": [
        DATA_ROOT_UWF / "periodic_hills_case_0p8_wall_profiles.npz",
        DATA_ROOT_UWF / "periodic_hills_case_1p2_wall_profiles.npz",
    ],
    "periodic_hills_param": [
        DATA_ROOT_EWO / "periodic_hills_param_alph05-10071-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-10071-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-10071-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-4071-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-4071-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-4071-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-7071-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-7071-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph05-7071-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-12-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-12-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-12-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-6-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-6-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-6-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-9-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-9-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph10-9-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-10929-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-10929-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-10929-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-13929-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-13929-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-13929-4048_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-7929-2024_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-7929-3036_wall_profiles.npz",
        DATA_ROOT_EWO / "periodic_hills_param_alph15-7929-4048_wall_profiles.npz",
    ],
}

HOLDOUT_SETS_HRCE: dict[str, list[Path]] = {
    "separation_bubble": [
        DATA_ROOT_EWO / "separation_bubble_caseB_wall_profiles.npz",
        DATA_ROOT_EWO / "separation_bubble_caseE_wall_profiles.npz",
    ],
    "periodic_hills_infamily": HOLDOUT_SETS["periodic_hills_infamily"],
    "periodic_hills_param": HOLDOUT_SETS["periodic_hills_param"],
}

LOGO_FOLDS_3: list[str] = ["periodic_hills", "bfs_dns", "nasa_hump"]

LOGO_FOLDS_4: list[str] = [
    "periodic_hills",
    "bfs_dns",
    "nasa_hump",
    "separation_bubble",
]


def load_training_data(
    geometry_keys: list[str] | None = None,
    y_plus_max: float = 300.0,
    retau_max: float | None = None,
    streamwise_context: bool = False,
    augmented_features: bool = False,
    use_hrce: bool = False,
    ode_intrinsic_features: bool = False,
    source_coeff_features: bool = False,
    source_coeff_augmented: bool = False,
) -> list[ProfileData]:
    """Load all training profiles from specified geometry groups.

    Args:
        geometry_keys: subset of TRAINING_SETS keys, or None for all
        y_plus_max: clip profiles at this y+ value
        retau_max: if set, exclude profiles with Re_tau > retau_max (for E3)
        streamwise_context: if True, include d²p/dx² as 7th feature
        ode_intrinsic_features: if True, use 5-feature ODE-intrinsic vector
        source_coeff_features: if True, use 6-feature source-coefficient vector
        source_coeff_augmented: if True, use 8-feature standard+SC vector

    Returns:
        list of ProfileData objects (ALL stations, NO subsampling)
    """
    dataset = TRAINING_SETS_HRCE if use_hrce else TRAINING_SETS
    keys = geometry_keys or list(dataset.keys())
    all_profiles: list[ProfileData] = []

    for key in keys:
        if key not in dataset:
            raise ValueError(f"Unknown training set: {key}. Available: {list(dataset.keys())}")
        for path in dataset[key]:
            if not path.exists():
                print(f"  [WARN] Missing: {path}")
                continue
            profiles = _load_npz_profiles(
                path, y_plus_max=y_plus_max, geometry_key=key,
                streamwise_context=streamwise_context,
                augmented_features=augmented_features,
                ode_intrinsic_features=ode_intrinsic_features,
                source_coeff_features=source_coeff_features,
                source_coeff_augmented=source_coeff_augmented,
            )
            if retau_max is not None:
                before = len(profiles)
                profiles = [
                    p for p in profiles
                    if float(p.features[0].exp() - 1) <= retau_max
                ]
                if before != len(profiles):
                    print(f"  Re_tau filter: {before} -> {len(profiles)} profiles [{key}]")
            print(f"  Loaded {len(profiles):>4d} profiles from {path.name} [{key}]")
            all_profiles.extend(profiles)

    print(f"  Total training profiles: {len(all_profiles)}")
    return all_profiles


def load_holdout_data(
    geometry_keys: list[str] | None = None,
    y_plus_max: float = 300.0,
    streamwise_context: bool = False,
    augmented_features: bool = False,
    use_hrce: bool = False,
    ode_intrinsic_features: bool = False,
    source_coeff_features: bool = False,
    source_coeff_augmented: bool = False,
) -> dict[str, list[ProfileData]]:
    """Load holdout profiles, grouped by geometry for U2 evaluation."""
    holdout = HOLDOUT_SETS_HRCE if use_hrce else HOLDOUT_SETS
    keys = geometry_keys or list(holdout.keys())
    result: dict[str, list[ProfileData]] = {}

    for key in keys:
        if key not in holdout:
            raise ValueError(f"Unknown holdout set: {key}. Available: {list(holdout.keys())}")
        profiles: list[ProfileData] = []
        for path in holdout[key]:
            if not path.exists():
                print(f"  [WARN] Missing holdout: {path}")
                continue
            p = _load_npz_profiles(
                path, y_plus_max=y_plus_max, geometry_key=key,
                streamwise_context=streamwise_context,
                augmented_features=augmented_features,
                ode_intrinsic_features=ode_intrinsic_features,
                source_coeff_features=source_coeff_features,
                source_coeff_augmented=source_coeff_augmented,
            )
            print(f"  Loaded {len(p):>4d} holdout profiles from {path.name} [{key}]")
            profiles.extend(p)
        result[key] = profiles

    total = sum(len(v) for v in result.values())
    print(f"  Total holdout profiles: {total}")
    return result


def load_separation_bubble_training(
    y_plus_max: float = 300.0,
    cases: list[str] | None = None,
) -> list[ProfileData]:
    """Load separation bubble profiles for use as training data.

    By default loads caseC (moved from holdout to training in SAM-DNWF).
    """
    cases = cases or ["caseC"]
    case_paths = {
        "caseC": DATA_ROOT_UWF / "separation_bubble_caseC_wall_profiles.npz",
        "caseB": DATA_ROOT_EWO / "separation_bubble_caseB_wall_profiles.npz",
        "caseE": DATA_ROOT_EWO / "separation_bubble_caseE_wall_profiles.npz",
    }
    profiles: list[ProfileData] = []
    for case in cases:
        path = case_paths.get(case)
        if path is None:
            raise ValueError(f"Unknown case: {case}. Available: {list(case_paths.keys())}")
        if not path.exists():
            print(f"  [WARN] Missing: {path}")
            continue
        p = _load_npz_profiles(path, y_plus_max=y_plus_max, geometry_key="separation_bubble")
        print(f"  Loaded {len(p):>4d} separation_bubble_{case} profiles for training")
        profiles.extend(p)
    return profiles


def load_incremental(
    level: int = 1,
    y_plus_max: float = 300.0,
    streamwise_context: bool = False,
) -> list[ProfileData]:
    """Load training data incrementally per the execution plan.

    Level 1: channel_dns + periodic_hills (validate pipeline)
    Level 2: + bfs_dns (second separation geometry)
    Level 3: + tbl_zpg (extend Re range)
    Level 4: + tbl_apg (full training corpus)
    """
    levels = {
        1: ["channel_dns", "periodic_hills"],
        2: ["channel_dns", "pipe_dns", "couette_dns", "periodic_hills", "bfs_dns"],
        3: ["channel_dns", "pipe_dns", "couette_dns", "periodic_hills", "bfs_dns", "tbl_zpg"],
        4: ["channel_dns", "pipe_dns", "couette_dns", "periodic_hills", "bfs_dns",
            "nasa_hump", "tbl_zpg", "tbl_apg"],
    }
    if level not in levels:
        raise ValueError(f"level must be 1-4, got {level}")

    print(f"Loading incremental level {level}: {levels[level]}")
    return load_training_data(
        levels[level], y_plus_max=y_plus_max,
        streamwise_context=streamwise_context,
    )
