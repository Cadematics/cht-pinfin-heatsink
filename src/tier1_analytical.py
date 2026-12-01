import json
import math
from pathlib import Path
import yaml


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))

    g = cfg["geometry"]
    f = cfg["fluid"]
    s = cfg["solid"]
    q_flux = float(cfg["loads"]["base_heat_flux_w_m2"])

    L_b = float(g["base_length_m"])
    W_b = float(g["base_width_m"])
    t_b = float(g["base_thickness_m"])
    H_duct = float(g["duct_height_m"])
    W_duct = float(g["duct_width_m"])
    D = float(g["pin_diameter_m"])
    H_p = float(g["pin_height_m"])
    S_L = float(g["pitch_streamwise_m"])
    S_T = float(g["pitch_transverse_m"])
    n_rows = int(g["n_rows"])
    n_cols = int(g["n_cols"])
    n_pins = n_rows * n_cols

    u_in = float(f["inlet_velocity_m_s"])
    T_in = float(f["inlet_temp_k"])
    rho_f = float(f["density_kg_m3"])
    nu_f = float(f["kinematic_viscosity_m2_s"])
    k_f = float(f["thermal_conductivity_w_mk"])
    cp_f = float(f["specific_heat_j_kgk"])
    Pr = float(f["prandtl"])

    k_s = float(s["thermal_conductivity_w_mk"])
    E_s = float(s["youngs_modulus_pa"])
    nu_s = float(s["poissons_ratio"])
    alpha_s = float(s["thermal_expansion_1_k"])

    # 1. Total heat input & bulk air temperature rise
    A_base = L_b * W_b
    Q_total_W = q_flux * A_base
    A_flow_inlet = W_duct * (H_duct - t_b)
    m_dot = rho_f * u_in * A_flow_inlet
    dT_air_bulk = Q_total_W / (m_dot * cp_f)
    T_out_bulk = T_in + dT_air_bulk

    # 2. Maximum inter-pin velocity & Reynolds number (Zukauskas staggered bank)
    S_D = math.sqrt(S_L**2 + (0.5 * S_T) ** 2)
    if 2.0 * (S_D - D) < (S_T - D):
        u_max = u_in * (S_T / (2.0 * (S_D - D)))
    else:
        u_max = u_in * (S_T / (S_T - D))

    Re_D_in = (u_in * D) / nu_f
    Re_D_max = (u_max * D) / nu_f

    # Zukauskas staggered correlation (Re_D_max in 10^3..2*10^5) with 3-row correction factor C2 ~ 0.86
    C2_rows = 0.86
    Nu_D = C2_rows * 0.35 * ((S_T / S_L) ** 0.2) * (Re_D_max**0.60) * (Pr**0.36)
    h_conv = (Nu_D * k_f) / D

    # 3. Single-pin efficiency & effective conjugate area
    m_fin = math.sqrt((4.0 * h_conv) / (k_s * D))
    L_c = H_p + 0.25 * D
    eta_fin = math.tanh(m_fin * L_c) / (m_fin * L_c)

    A_pin_wet = math.pi * D * H_p + 0.25 * math.pi * D**2
    A_base_exposed = A_base - n_pins * (0.25 * math.pi * D**2)
    A_eff = A_base_exposed + n_pins * eta_fin * A_pin_wet

    # Mean baseplate temperature & overall thermal resistance
    T_film_mean = 0.5 * (T_in + T_out_bulk)
    dT_conv = Q_total_W / (h_conv * A_eff)
    dT_cond_base = (q_flux * t_b) / k_s
    T_base_mean = T_film_mean + dT_conv
    T_bottom_mean = T_base_mean + dT_cond_base
    R_th_K_W = (T_bottom_mean - T_in) / Q_total_W

    # 4. Staggered bank pressure drop estimate (Zukauskas friction factor f ~ 0.42, chi ~ 1.05)
    f_bank = 0.42
    chi_geom = 1.05
    dP_pa = n_rows * chi_geom * f_bank * (0.5 * rho_f * u_max**2)

    # 5. Clamped rectangular plate thermal expansion & dome bow estimate
    dT_plate = T_base_mean - T_in
    # Fully constrained in-plane biaxial thermal stress: sigma = E * alpha * dT / (1 - nu)
    sigma_constrained_mpa = (E_s * alpha_s * dT_plate / (1.0 - nu_s)) * 1e-6
    # Upward thermal bow from through-thickness gradient + eccentric pin restraint
    dT_through = dT_cond_base + 0.35 * dT_plate
    kappa_therm = (alpha_s * dT_through) / t_b
    delta_bow_um = (kappa_therm * (W_b**2) / 8.0) * 1e6

    results = {
        "tier": "Tier 1 - Analytical Staggered Pin-Fin & Thermo-Elastic Baseline",
        "thermal_hydraulics": {
            "total_heat_W": round(Q_total_W, 2),
            "Re_D_inlet": round(Re_D_in, 1),
            "Re_D_max": round(Re_D_max, 1),
            "u_max_m_s": round(u_max, 3),
            "Nu_D": round(Nu_D, 2),
            "h_conv_W_m2K": round(h_conv, 2),
            "pin_fin_efficiency": round(eta_fin, 4),
            "outlet_bulk_temp_K": round(T_out_bulk, 2),
            "mean_baseplate_temp_K": round(T_base_mean, 2),
            "thermal_resistance_K_W": round(R_th_K_W, 4),
            "pressure_drop_Pa": round(dP_pa, 2),
        },
        "thermo_mechanics": {
            "mean_temp_rise_K": round(dT_plate, 2),
            "ideal_biaxial_clamped_stress_MPa": round(sigma_constrained_mpa, 2),
            "estimated_dome_bow_um": round(delta_bow_um, 2),
        },
    }

    out_path = root / "results" / "tier1_analytical.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Tier 1: Staggered 3x3 Copper Pin-Fin Analytical Summary ===")
    print(f"Total Heat Input  : {Q_total_W:.1f} W (q'' = {q_flux*1e-4:.2f} W/cm^2)")
    print(f"Reynolds Numbers  : Re_D(in) = {Re_D_in:.0f} | Re_D(max) = {Re_D_max:.0f} (u_max = {u_max:.2f} m/s)")
    print(f"Convection & Fin  : h = {h_conv:.1f} W/m^2K | eta_fin = {eta_fin:.3f}")
    print(f"Thermal Metrics   : T_base(mean) = {T_base_mean:.2f} K | R_th = {R_th_K_W:.4f} K/W | dP = {dP_pa:.1f} Pa")
    print(f"Thermo-Elasticity : Dome bow ~ {delta_bow_um:.1f} um | Constrained stress ~ {sigma_constrained_mpa:.1f} MPa")
    print(f"Saved JSON        : {out_path}")


if __name__ == "__main__":
    main()
