import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import yaml


class PinFinSurrogateMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 64, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def physics_eval_point(
    u_in: float,
    D: float,
    S_L: float,
    S_T: float,
    cfg: dict,
    anchor: dict[str, float],
) -> tuple[float, float, float, float]:
    """Evaluate (R_th [K/W], dP [Pa], dome_bow_um [um], max_vm_mpa [MPa]) for a design point."""
    g = cfg["geometry"]
    f = cfg["fluid"]
    s = cfg["solid"]
    q_flux = float(cfg["loads"]["base_heat_flux_w_m2"])

    L_b = float(g["base_length_m"])
    W_b = float(g["base_width_m"])
    t_b = float(g["base_thickness_m"])
    H_duct = float(g["duct_height_m"])
    W_duct = float(g["duct_width_m"])
    H_p = float(g["pin_height_m"])
    n_rows = int(g["n_rows"])
    n_cols = int(g["n_cols"])
    n_pins = n_rows * n_cols

    rho_f = float(f["density_kg_m3"])
    nu_f = float(f["kinematic_viscosity_m2_s"])
    k_f = float(f["thermal_conductivity_w_mk"])
    cp_f = float(f["specific_heat_j_kgk"])
    Pr = float(f["prandtl"])
    T_in = float(f["inlet_temp_k"])

    k_s = float(s["thermal_conductivity_w_mk"])
    E_s = float(s["youngs_modulus_pa"])
    nu_s = float(s["poissons_ratio"])
    alpha_s = float(s["thermal_expansion_1_k"])

    Q_total = q_flux * L_b * W_b
    m_dot = rho_f * u_in * W_duct * max(H_duct - t_b, 1e-4)

    # Inter-pin minimum transverse/diagonal gap
    S_D = math.sqrt(S_L**2 + (0.5 * S_T) ** 2)
    min_gap = max(min(S_T - D, 2.0 * (S_D - D)), 0.15 * D)
    u_max = u_in * (S_T / min_gap)

    Re_max = max((u_max * D) / nu_f, 10.0)
    Nu_D = 0.86 * 0.35 * ((S_T / max(S_L, 1e-4)) ** 0.2) * (Re_max**0.60) * (Pr**0.36)
    h_conv = max((Nu_D * k_f) / max(D, 1e-4), 5.0)

    m_fin = math.sqrt((4.0 * h_conv) / (k_s * max(D, 1e-4)))
    L_c = H_p + 0.25 * D
    eta_fin = math.tanh(m_fin * L_c) / max(m_fin * L_c, 1e-9)

    A_pin = math.pi * D * H_p + 0.25 * math.pi * D**2
    A_base_exp = max(L_b * W_b - n_pins * 0.25 * math.pi * D**2, 0.1 * L_b * W_b)
    A_eff = max(A_base_exp + n_pins * eta_fin * A_pin, 1e-5)

    T_out = T_in + Q_total / max(m_dot * cp_f, 1e-6)
    T_film = 0.5 * (T_in + T_out)
    T_base = T_film + Q_total / (h_conv * A_eff) + (q_flux * t_b) / k_s
    R_th = max((T_base - T_in) / max(Q_total, 1e-6), 1e-4)

    # Pressure drop scales with row count, pitch blockage, and dynamic head
    blockage_factor = (D / max(S_T, 1e-4)) ** 1.4 * (0.022 / max(S_L, 1e-4)) ** 0.5
    dP = max(n_rows * 1.15 * blockage_factor * (0.5 * rho_f * u_max**2) * 12.0, 1.0)

    # Thermo-structural dome bow (um) and clamped-edge von Mises stress (MPa)
    dT = max(T_base - T_in, 0.0)
    dT_grad = (q_flux * t_b) / k_s + 0.35 * dT
    bow_um = max(((alpha_s * dT_grad / max(t_b, 1e-4)) * (W_b**2) / 8.0) * 1e6 * 3.0, 0.0)
    # Pin stiffness adds slight restraint to baseplate bowing
    stiffness_ratio = (n_pins * (D**2) * H_p) / max(L_b * W_b * t_b, 1e-9)
    bow_um *= 1.0 / (1.0 + 0.18 * stiffness_ratio)

    vm_mpa = max((E_s * alpha_s * dT / (1.0 - nu_s)) * 1e-6 * 0.85, 0.1)

    # Apply subtle calibration scaling if Tier 1 / Tier 3 outputs already exist
    R_th *= anchor.get("r_th_scale", 1.0)
    dP *= anchor.get("dp_scale", 1.0)
    bow_um *= anchor.get("bow_scale", 1.0)
    vm_mpa *= anchor.get("vm_scale", 1.0)

    return float(R_th), float(dP), float(bow_um), float(vm_mpa)


def load_anchors(root: Path, cfg: dict) -> dict[str, float]:
    anchors: dict[str, float] = {
        "r_th_scale": 1.0,
        "dp_scale": 1.0,
        "bow_scale": 1.0,
        "vm_scale": 1.0,
    }
    t1_path = root / "results" / "tier1_analytical.json"
    t3_path = root / "results" / "tier3_thermomech_ccx.json"

    g = cfg["geometry"]
    f = cfg["fluid"]
    q_total = float(cfg["loads"]["base_heat_flux_w_m2"]) * float(g["base_length_m"]) * float(g["base_width_m"])
    u_nom = float(f["inlet_velocity_m_s"])
    D_nom = float(g["pin_diameter_m"])
    SL_nom = float(g["pitch_streamwise_m"])
    ST_nom = float(g["pitch_transverse_m"])

    base_rth, base_dp, base_bow, base_vm = physics_eval_point(u_nom, D_nom, SL_nom, ST_nom, cfg, anchors)

    if t1_path.is_file():
        t1 = json.loads(t1_path.read_text(encoding="utf-8"))
        th = t1.get("thermal_hydraulics", {})
        if th.get("thermal_resistance_K_W") and base_rth > 0:
            anchors["r_th_scale"] = float(th["thermal_resistance_K_W"]) / base_rth
        if th.get("pressure_drop_Pa") and base_dp > 0:
            anchors["dp_scale"] = float(th["pressure_drop_Pa"]) / base_dp

    if t3_path.is_file():
        t3 = json.loads(t3_path.read_text(encoding="utf-8"))
        t_mean = t3.get("solid_temp_mean_K")
        if t_mean is not None and q_total > 0:
            t_in = float(f["inlet_temp_k"])
            rth_t3 = max((float(t_mean) - t_in) / q_total, 1e-4)
            if base_rth > 0:
                anchors["r_th_scale"] = rth_t3 / base_rth

        ccx_m = t3.get("ccx_metrics", {})
        if ccx_m.get("max_uy_um") is not None and float(ccx_m["max_uy_um"]) > 0 and base_bow > 0:
            anchors["bow_scale"] = float(ccx_m["max_uy_um"]) / base_bow
        if ccx_m.get("max_von_mises_mpa") is not None and float(ccx_m["max_von_mises_mpa"]) > 0 and base_vm > 0:
            anchors["vm_scale"] = float(ccx_m["max_von_mises_mpa"]) / base_vm

    return anchors


def pareto_front(candidates: list[dict[str, float]]) -> list[dict[str, float]]:
    """Return non-dominated designs minimizing both R_th [K/W] and dome_bow_um [um]."""
    front: list[dict[str, float]] = []
    for i, a in enumerate(candidates):
        dominated = False
        for j, b in enumerate(candidates):
            if i == j:
                continue
            if (
                b["thermal_resistance_K_W"] <= a["thermal_resistance_K_W"]
                and b["dome_bow_um"] <= a["dome_bow_um"]
                and (
                    b["thermal_resistance_K_W"] < a["thermal_resistance_K_W"]
                    or b["dome_bow_um"] < a["dome_bow_um"]
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda item: item["thermal_resistance_K_W"])
    return front


def main() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_anchors(root, cfg)

    # Sample design & operating space: [u_in (m/s), D (mm), S_L (mm), S_T (mm)]
    n_samples = 900
    u_vals = rng.uniform(4.0, 14.0, size=n_samples)
    d_vals = rng.uniform(5.0, 11.0, size=n_samples)
    sl_vals = rng.uniform(16.0, 28.0, size=n_samples)
    st_vals = rng.uniform(14.0, 24.0, size=n_samples)

    X_raw = np.column_stack([u_vals, d_vals, sl_vals, st_vals]).astype(np.float32)
    Y_raw = np.zeros((n_samples, 4), dtype=np.float32)

    for idx in range(n_samples):
        rth, dp, bow, vm = physics_eval_point(
            u_in=float(u_vals[idx]),
            D=float(d_vals[idx]) * 1e-3,
            S_L=float(sl_vals[idx]) * 1e-3,
            S_T=float(st_vals[idx]) * 1e-3,
            cfg=cfg,
            anchor=anchors,
        )
        Y_raw[idx] = [rth, dp, bow, vm]

    # Normalize inputs and targets
    x_mean = X_raw.mean(axis=0)
    x_std = np.maximum(X_raw.std(axis=0), 1e-6)
    y_mean = Y_raw.mean(axis=0)
    y_std = np.maximum(Y_raw.std(axis=0), 1e-6)

    X_norm = (X_raw - x_mean) / x_std
    Y_norm = (Y_raw - y_mean) / y_std

    split = int(0.8 * n_samples)
    X_train = torch.tensor(X_norm[:split], dtype=torch.float32)
    Y_train = torch.tensor(Y_norm[:split], dtype=torch.float32)
    X_val = torch.tensor(X_norm[split:], dtype=torch.float32)
    Y_val_raw = Y_raw[split:]

    model = PinFinSurrogateMLP(in_dim=4, hidden_dim=64, out_dim=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(1, 351):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, Y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred_raw = model(X_val).numpy() * y_std + y_mean

    val_mae = np.mean(np.abs(val_pred_raw - Y_val_raw), axis=0)
    val_mape_pct = np.mean(np.abs(val_pred_raw - Y_val_raw) / np.maximum(np.abs(Y_val_raw), 1e-6), axis=0) * 100.0

    # Export ONNX model
    onnx_path = results_dir / "pinfin_surrogate.onnx"
    dummy_input = torch.zeros((1, 4), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input_normalized"],
        output_names=["output_normalized"],
        opset_version=14,
        dynamo=False,
    )

    # Evaluate trade-off design sweep at nominal air velocity u_in = 8.0 m/s
    u_nom_mps = float(cfg["fluid"]["inlet_velocity_m_s"])
    grid_candidates: list[dict[str, float]] = []
    grid_inputs: list[list[float]] = []
    for d_mm in np.linspace(5.5, 10.5, 6):
        for sl_mm in np.linspace(18.0, 26.0, 5):
            for st_mm in np.linspace(15.0, 22.0, 5):
                grid_inputs.append([u_nom_mps, float(d_mm), float(sl_mm), float(st_mm)])

    grid_arr = np.array(grid_inputs, dtype=np.float32)
    grid_norm = torch.tensor((grid_arr - x_mean) / x_std, dtype=torch.float32)
    with torch.no_grad():
        grid_pred = model(grid_norm).numpy() * y_std + y_mean

    for inp_row, out_row in zip(grid_inputs, grid_pred):
        grid_candidates.append(
            {
                "u_in_m_s": round(inp_row[0], 2),
                "D_mm": round(inp_row[1], 2),
                "S_L_mm": round(inp_row[2], 2),
                "S_T_mm": round(inp_row[3], 2),
                "thermal_resistance_K_W": round(float(out_row[0]), 4),
                "pressure_drop_Pa": round(float(out_row[1]), 2),
                "dome_bow_um": round(float(out_row[2]), 2),
                "max_von_mises_mpa": round(float(out_row[3]), 2),
            }
        )

    front = pareto_front(grid_candidates)
    # Pick a balanced knee design minimizing normalized R_th + normalized dome bow
    r_arr = np.array([c["thermal_resistance_K_W"] for c in front])
    b_arr = np.array([c["dome_bow_um"] for c in front])
    r_score = (r_arr - r_arr.min()) / max(r_arr.max() - r_arr.min(), 1e-6)
    b_score = (b_arr - b_arr.min()) / max(b_arr.max() - b_arr.min(), 1e-6)
    best_idx = int(np.argmin(r_score + b_score))
    recommended_design = front[best_idx]

    summary = {
        "tier": "Tier 4 - PyTorch Surrogate & Pareto Design Optimization",
        "anchors_used": {k: round(v, 4) for k, v in anchors.items()},
        "normalization": {
            "x_mean": [round(float(v), 4) for v in x_mean],
            "x_std": [round(float(v), 4) for v in x_std],
            "y_mean": [round(float(v), 4) for v in y_mean],
            "y_std": [round(float(v), 4) for v in y_std],
        },
        "validation_metrics": {
            "mae": {
                "thermal_resistance_K_W": round(float(val_mae[0]), 5),
                "pressure_drop_Pa": round(float(val_mae[1]), 2),
                "dome_bow_um": round(float(val_mae[2]), 2),
                "max_von_mises_mpa": round(float(val_mae[3]), 2),
            },
            "mape_percent": {
                "thermal_resistance_K_W": round(float(val_mape_pct[0]), 2),
                "pressure_drop_Pa": round(float(val_mape_pct[1]), 2),
                "dome_bow_um": round(float(val_mape_pct[2]), 2),
                "max_von_mises_mpa": round(float(val_mape_pct[3]), 2),
            },
        },
        "onnx_model_path": str(onnx_path),
        "pareto_front_count": len(front),
        "recommended_balanced_design": recommended_design,
        "pareto_front_sample": front[:8],
    }

    out_json = results_dir / "tier4_surrogate.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()