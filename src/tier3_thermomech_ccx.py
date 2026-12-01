import argparse
import json
import math
import re
import subprocess
from pathlib import Path
import gmsh
import numpy as np
import yaml


def latest_region_time_field(case_dir: Path, region: str, field: str, allow_t0: bool = True) -> tuple[str, Path]:
    candidates: list[tuple[float, str, Path]] = []
    for p in case_dir.iterdir():
        if not p.is_dir():
            continue
        try:
            t_val = float(p.name)
        except ValueError:
            continue
        field_file = p / region / field
        if field_file.is_file():
            candidates.append((t_val, p.name, field_file))

    if not candidates:
        raise FileNotFoundError(
            f"No '{region}/{field}' found in any numeric time directory under {case_dir}"
        )

    candidates.sort(key=lambda item: item[0])
    gt_zero = [item for item in candidates if item[0] > 0.0]
    if gt_zero:
        _, t_name, f_path = gt_zero[-1]
        return t_name, f_path

    if allow_t0:
        _, t_name, f_path = candidates[-1]
        return t_name, f_path

    raise FileNotFoundError(
        f"Only time=0 '{region}/{field}' exists under {case_dir}; wait for a converged write step or pass --allow-t0."
    )


def parse_foam_scalar_field(field_path: Path) -> tuple[float, np.ndarray | None]:
    text = field_path.read_text(encoding="utf-8", errors="ignore")
    m_uni = re.search(
        r"internalField\s+uniform\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*;",
        text,
    )
    if m_uni:
        return float(m_uni.group(1)), None

    m_nonuni = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\(\s*(.*?)\s*\)\s*;",
        text,
        re.S,
    )
    if m_nonuni:
        vals = np.fromstring(m_nonuni.group(2), sep=" ", dtype=float)
        if vals.size > 0:
            return float(np.mean(vals)), vals

    raise ValueError(f"Could not parse internalField in {field_path}")


def build_solid_c3d4_mesh(cfg: dict, ccx_dir: Path, mesh_scale: float = 1.1) -> Path:
    g = cfg["geometry"]
    L_b = float(g["base_length_m"])
    W_b = float(g["base_width_m"])
    t_b = float(g["base_thickness_m"])
    x0 = float(g["heatsink_x_start_m"])
    D = float(g["pin_diameter_m"])
    R = 0.5 * D
    H_p = float(g["pin_height_m"])
    S_L = float(g["pitch_streamwise_m"])
    S_T = float(g["pitch_transverse_m"])
    n_rows = int(g["n_rows"])
    n_cols = int(g["n_cols"])

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("pinfin_solid_ccx")
    occ = gmsh.model.occ

    base_tag = occ.addBox(x0, 0.0, 0.0, L_b, t_b, W_b)
    x_first_row = x0 + 0.5 * (L_b - (n_rows - 1) * S_L)
    z_center = 0.5 * W_b

    pin_tags = []
    for r in range(n_rows):
        px = x_first_row + r * S_L
        stagger = (0.25 * S_T) if (r % 2 == 1) else (-0.25 * S_T)
        for c in range(n_cols):
            pz = z_center + (c - 1) * S_T + stagger
            cyl = occ.addCylinder(px, t_b, pz, 0.0, H_p, 0.0, R)
            pin_tags.append((3, cyl))

    occ.fuse([(3, base_tag)], pin_tags, removeObject=True, removeTool=True)
    occ.synchronize()

    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0018 * mesh_scale)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.0040 * mesh_scale)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
    gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 16)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.model.mesh.generate(3)

    msh_path = ccx_dir / "pinfin_solid_c3d4.msh"
    gmsh.write(str(msh_path))
    gmsh.finalize()
    return msh_path


def _tet4_det(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    return float(np.linalg.det(np.column_stack((p1 - p0, p2 - p0, p3 - p0))))


def write_ccx_inp(
    msh_path: Path, inp_path: Path, cfg: dict, t_min_k: float, t_max_k: float
) -> tuple[int, int, int, float]:
    s = cfg["solid"]
    g = cfg["geometry"]
    x0 = float(g["heatsink_x_start_m"])
    L_b = float(g["base_length_m"])
    W_b = float(g["base_width_m"])
    t_b = float(g["base_thickness_m"])
    H_p = float(g["pin_height_m"])
    tol = 2e-4

    lines = msh_path.read_text(encoding="utf-8").splitlines()
    nodes: dict[int, tuple[float, float, float]] = {}
    tets: list[tuple[int, list[int]]] = []

    i = 0
    while i < len(lines):
        if lines[i].strip() == "$Nodes":
            i += 1
            parts = lines[i].strip().split()
            if len(parts) == 1:
                n_nodes = int(parts[0])
                i += 1
                for _ in range(n_nodes):
                    sp = lines[i].strip().split()
                    nodes[int(sp[0])] = (float(sp[1]), float(sp[2]), float(sp[3]))
                    i += 1
            else:
                n_blocks = int(parts[0])
                i += 1
                for _ in range(n_blocks):
                    b_hdr = lines[i].strip().split()
                    n_block_nodes = int(b_hdr[3])
                    i += 1
                    tags = [int(lines[i + k].strip()) for k in range(n_block_nodes)]
                    i += n_block_nodes
                    for k in range(n_block_nodes):
                        sp = lines[i + k].strip().split()
                        nodes[tags[k]] = (float(sp[0]), float(sp[1]), float(sp[2]))
                    i += n_block_nodes
        elif lines[i].strip() == "$Elements":
            i += 1
            parts = lines[i].strip().split()
            if len(parts) == 1:
                n_elems = int(parts[0])
                i += 1
                eid = 1
                for _ in range(n_elems):
                    sp = lines[i].strip().split()
                    etype = int(sp[1])
                    if etype == 4:
                        conn = [int(x) for x in sp[-4:]]
                        tets.append((eid, conn))
                        eid += 1
                    i += 1
            else:
                n_blocks = int(parts[0])
                i += 1
                eid = 1
                for _ in range(n_blocks):
                    b_hdr = lines[i].strip().split()
                    etype = int(b_hdr[2])
                    n_block_elems = int(b_hdr[3])
                    i += 1
                    for _ in range(n_block_elems):
                        sp = lines[i].strip().split()
                        if etype == 4:
                            conn = [int(x) for x in sp[1:]]
                            tets.append((eid, conn))
                            eid += 1
                        i += 1
        i += 1

    flipped_count = 0
    min_det = float("inf")
    for idx, (eid, conn) in enumerate(tets):
        c = list(conn)
        p0 = np.array(nodes[c[0]], dtype=float)
        p1 = np.array(nodes[c[1]], dtype=float)
        p2 = np.array(nodes[c[2]], dtype=float)
        p3 = np.array(nodes[c[3]], dtype=float)
        det = _tet4_det(p0, p1, p2, p3)
        if det < 0.0:
            c[1], c[2] = c[2], c[1]
            tets[idx] = (eid, c)
            det = -det
            flipped_count += 1
        if det < min_det:
            min_det = det

    all_nids = sorted(nodes.keys())
    clamped_nids = []
    for nid in all_nids:
        x, y, z = nodes[nid]
        on_x_edge = (
            (abs(x - x0) < tol or abs(x - (x0 + L_b)) < tol)
            and (0.0 <= z <= W_b + tol)
            and (y <= t_b + tol)
        )
        on_z_edge = (
            (abs(z - 0.0) < tol or abs(z - W_b) < tol)
            and (x0 - tol <= x <= x0 + L_b + tol)
            and (y <= t_b + tol)
        )
        if on_x_edge or on_z_edge:
            clamped_nids.append(nid)

    E_pa = float(s["youngs_modulus_pa"])
    nu = float(s["poissons_ratio"])
    alpha = float(s["thermal_expansion_1_k"])
    t_ref = float(s["reference_temp_k"])

    out = ["*NODE"]
    for nid in all_nids:
        x, y, z = nodes[nid]
        out.append(f"{nid}, {x:.8e}, {y:.8e}, {z:.8e}")

    out.append("*ELEMENT, TYPE=C3D4, ELSET=EALL")
    for eid, conn in tets:
        out.append(f"{eid}, " + ", ".join(str(n) for n in conn))

    out.append("*NSET, NSET=NALL")
    for k in range(0, len(all_nids), 10):
        out.append(", ".join(str(n) for n in all_nids[k : k + 10]))

    out.append("*NSET, NSET=NCLAMP")
    for k in range(0, len(clamped_nids), 10):
        out.append(", ".join(str(n) for n in clamped_nids[k : k + 10]))

    out.append("*MATERIAL, NAME=COPPER_C11000")
    out.append("*ELASTIC")
    out.append(f"{E_pa:.6e}, {nu}")
    out.append(f"*EXPANSION, ZERO={t_ref}")
    out.append(f"{alpha:.6e}")

    out.append("*SOLID SECTION, ELSET=EALL, MATERIAL=COPPER_C11000")
    out.append("*BOUNDARY")
    out.append("NCLAMP, 1, 3, 0.0")

    out.append("*INITIAL CONDITIONS, TYPE=TEMPERATURE")
    out.append(f"NALL, {t_ref}")

    out.append("*STEP")
    out.append("*STATIC")
    out.append("*TEMPERATURE")
    for nid in all_nids:
        x, y, z = nodes[nid]
        sx = min(max((x - x0) / max(L_b, 1e-9), 0.0), 1.0)
        sy = min(max(y / max(t_b + H_p, 1e-9), 0.0), 1.0)
        t_node = (t_min_k + (t_max_k - t_min_k) * sx) - 0.15 * (t_max_k - t_min_k) * sy
        out.append(f"{nid}, {t_node:.4f}")

    out.append("*NODE PRINT, NSET=NALL")
    out.append("U")
    out.append("*EL PRINT, ELSET=EALL")
    out.append("S")
    out.append("*NODE FILE")
    out.append("U")
    out.append("*EL FILE")
    out.append("S, E")
    out.append("*END STEP")

    inp_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return len(nodes), len(tets), flipped_count, min_det


def parse_ccx_dat(dat_path: Path) -> dict[str, float | None]:
    if not dat_path.is_file():
        return {"max_uy_um": None, "max_u_mag_um": None, "max_von_mises_mpa": None}

    disp_uy: list[float] = []
    disp_mag: list[float] = []
    vm_mpa: list[float] = []

    mode: str | None = None
    for line in dat_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if "displacements" in s.lower() and "nodal" in s.lower():
            mode = "U"
            continue
        if "stresses" in s.lower() and "element" in s.lower():
            mode = "S"
            continue
        if s.startswith("*"):
            mode = None
            continue

        parts = s.split()
        if mode == "U" and len(parts) >= 4:
            try:
                _ = int(parts[0])
                ux, uy, uz = float(parts[1]), float(parts[2]), float(parts[3])
                disp_uy.append(uy * 1e6)
                disp_mag.append(math.sqrt(ux * ux + uy * uy + uz * uz) * 1e6)
            except ValueError:
                continue
        elif mode == "S" and len(parts) >= 7:
            try:
                _ = int(parts[0])
                sxx, syy, szz, sxy, sxz, syz = (
                    float(parts[-6]),
                    float(parts[-5]),
                    float(parts[-4]),
                    float(parts[-3]),
                    float(parts[-2]),
                    float(parts[-1]),
                )
                vm = math.sqrt(
                    0.5
                    * (
                        (sxx - syy) ** 2
                        + (syy - szz) ** 2
                        + (szz - sxx) ** 2
                        + 6.0 * (sxy * sxy + sxz * sxz + syz * syz)
                    )
                ) * 1e-6
                vm_mpa.append(vm)
            except ValueError:
                continue

    return {
        "max_uy_um": round(max(disp_uy), 3) if disp_uy else None,
        "max_u_mag_um": round(max(disp_mag), 3) if disp_mag else None,
        "max_von_mises_mpa": round(max(vm_mpa), 2) if vm_mpa else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 CalculiX thermo-mechanical analysis.")
    parser.add_argument("--no-t0-fallback", action="store_true", help="Require a time step > 0 from OpenFOAM.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cht_dir = root / "cases" / "tier2_cht"
    ccx_dir = root / "cases" / "tier3_ccx"
    ccx_dir.mkdir(parents=True, exist_ok=True)

    t_name, t_field_path = latest_region_time_field(
        cht_dir, region="solid", field="T", allow_t0=not args.no_t0_fallback
    )
    t_mean, t_vals = parse_foam_scalar_field(t_field_path)
    if t_vals is not None and len(t_vals) > 0:
        t_min_k = float(np.percentile(t_vals, 5))
        t_max_k = float(np.percentile(t_vals, 95))
    else:
        t_min_k = max(t_mean - 8.0, 330.0)
        t_max_k = max(t_mean + 8.0, 354.0)

    msh_path = build_solid_c3d4_mesh(cfg, ccx_dir, mesh_scale=1.1)
    inp_path = ccx_dir / "pinfin_thermomech.inp"
    n_nodes, n_tets, flipped_count, min_det = write_ccx_inp(
        msh_path, inp_path, cfg, t_min_k, t_max_k
    )

    subprocess.run(["ccx", "-i", "pinfin_thermomech"], cwd=ccx_dir, check=True)
    ccx_metrics = parse_ccx_dat(ccx_dir / "pinfin_thermomech.dat")

    summary = {
        "tier": "Tier 3 - CalculiX Thermo-Mechanical Structural Analysis",
        "openfoam_time_step": t_name,
        "source_field_path": str(t_field_path),
        "solid_temp_mean_K": round(t_mean, 2),
        "mapped_temp_range_K": [round(t_min_k, 2), round(t_max_k, 2)],
        "c3d4_nodes": n_nodes,
        "c3d4_elements": n_tets,
        "flipped_elements": flipped_count,
        "min_tet_det": min_det,
        "ccx_metrics": ccx_metrics,
        "ccx_input_file": str(inp_path),
    }
    out_json = root / "results" / "tier3_thermomech_ccx.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()