import matplotlib
matplotlib.use("Agg")
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import yaml


def parse_frd_metrics(frd_path: Path) -> dict[str, float | None]:
    if not frd_path.is_file():
        return {"max_uy_um": None, "max_u_mag_um": None, "max_von_mises_mpa": None}

    uy_vals: list[float] = []
    umag_vals: list[float] = []
    vm_vals: list[float] = []

    block = None
    for line in frd_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(" -4  DISP"):
            block = "DISP"
            continue
        if line.startswith(" -4  STRESS"):
            block = "STRESS"
            continue
        if line.startswith(" -3"):
            block = None
            continue

        if block == "DISP" and line.startswith(" -1"):
            try:
                ux = float(line[13:25])
                uy = float(line[25:37])
                uz = float(line[37:49])
                uy_vals.append(uy * 1e6)
                umag_vals.append(math.sqrt(ux * ux + uy * uy + uz * uz) * 1e6)
            except ValueError:
                continue
        elif block == "STRESS" and line.startswith(" -1"):
            try:
                sxx = float(line[13:25])
                syy = float(line[25:37])
                szz = float(line[37:49])
                sxy = float(line[49:61])
                syz = float(line[61:73])
                szx = float(line[73:85])
                vm = math.sqrt(
                    0.5
                    * (
                        (sxx - syy) ** 2
                        + (syy - szz) ** 2
                        + (szz - sxx) ** 2
                        + 6.0 * (sxy * sxy + syz * syz + szx * szx)
                    )
                ) * 1e-6
                vm_vals.append(vm)
            except ValueError:
                continue

    return {
        "max_uy_um": round(max(uy_vals), 2) if uy_vals else None,
        "max_u_mag_um": round(max(umag_vals), 2) if umag_vals else None,
        "max_von_mises_mpa": round(max(vm_vals), 2) if vm_vals else None,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    t_in = float(cfg["fluid"]["inlet_temp_k"])
    q_total = (
        float(cfg["loads"]["base_heat_flux_w_m2"])
        * float(cfg["geometry"]["base_length_m"])
        * float(cfg["geometry"]["base_width_m"])
    )

    t1 = json.loads((root / "results" / "tier1_analytical.json").read_text(encoding="utf-8"))
    t3_path = root / "results" / "tier3_thermomech_ccx.json"
    t3 = json.loads(t3_path.read_text(encoding="utf-8"))
    t4 = json.loads((root / "results" / "tier4_surrogate.json").read_text(encoding="utf-8"))

    frd_metrics = parse_frd_metrics(root / "cases" / "tier3_ccx" / "pinfin_thermomech.frd")
    t3["ccx_metrics"] = frd_metrics
    t3_path.write_text(json.dumps(t3, indent=2), encoding="utf-8")

    t_mean_of = float(t3["solid_temp_mean_K"])
    t_min_of, t_max_of = t3["mapped_temp_range_K"]
    r_th_of = round((t_mean_of - t_in) / q_total, 4)

    comparison = {
        "Tier 1 (Analytical Zukauskas + Kirchhoff)": {
            "T_base_mean_K": t1["thermal_hydraulics"]["mean_baseplate_temp_K"],
            "R_th_K_W": t1["thermal_hydraulics"]["thermal_resistance_K_W"],
            "dP_Pa": t1["thermal_hydraulics"]["pressure_drop_Pa"],
            "dome_bow_um": t1["thermo_mechanics"]["estimated_dome_bow_um"],
            "max_stress_MPa": t1["thermo_mechanics"]["ideal_biaxial_clamped_stress_MPa"],
        },
        f"Tier 2/3 (OpenFOAM t={t3['openfoam_time_step']} + CalculiX)": {
            "T_base_mean_K": t_mean_of,
            "T_range_K": [t_min_of, t_max_of],
            "R_th_K_W": r_th_of,
            "dome_bow_um": frd_metrics["max_uy_um"],
            "max_stress_MPa": frd_metrics["max_von_mises_mpa"],
        },
        "Tier 4 (PyTorch/ONNX Balanced Optimum)": t4["recommended_balanced_design"],
    }

    out_json = root / "results" / "cross_tier_comparison.json"
    out_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    labels = ["Tier 1\n(Analytical)", "Tier 2+3\n(OF + CCX)", "Tier 4\n(Optimum)"]

    r_vals = [
        t1["thermal_hydraulics"]["thermal_resistance_K_W"],
        r_th_of,
        t4["recommended_balanced_design"]["thermal_resistance_K_W"],
    ]
    bow_vals = [
        t1["thermo_mechanics"]["estimated_dome_bow_um"],
        frd_metrics["max_uy_um"] or 0.0,
        t4["recommended_balanced_design"]["dome_bow_um"],
    ]
    vm_vals = [
        t1["thermo_mechanics"]["ideal_biaxial_clamped_stress_MPa"],
        frd_metrics["max_von_mises_mpa"] or 0.0,
        t4["recommended_balanced_design"]["max_von_mises_mpa"],
    ]

    axes[0].bar(labels, r_vals, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[0].set_title("Thermal Resistance $R_{th}$ [K/W]")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(labels, bow_vals, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[1].set_title("Upward Dome Bow $\\delta_y$ [$\\mu$m]")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(labels, vm_vals, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[2].set_title("Max Clamped Stress $\\sigma_{vm}$ [MPa]")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = root / "results" / "cross_tier_benchmark.png"
    plt.savefig(fig_path, dpi=180)
    print(f"Saved comparison figure: {fig_path}")


if __name__ == "__main__":
    main()