import math
from pathlib import Path
import gmsh
import yaml


def build_conformal_cht_mesh(cfg: dict, out_dir: Path, mesh_scale: float = 1.0) -> None:
    g = cfg["geometry"]
    L_b = float(g["base_length_m"])
    W_b = float(g["base_width_m"])
    t_b = float(g["base_thickness_m"])
    H_duct = float(g["duct_height_m"])
    W_duct = float(g["duct_width_m"])
    L_duct = float(g["duct_length_m"])
    x0 = float(g["heatsink_x_start_m"])
    D = float(g["pin_diameter_m"])
    R = 0.5 * D
    H_p = float(g["pin_height_m"])
    S_L = float(g["pitch_streamwise_m"])
    S_T = float(g["pitch_transverse_m"])
    n_rows = int(g["n_rows"])
    n_cols = int(g["n_cols"])

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("pinfin_cht")
    occ = gmsh.model.occ

    # 1. Copper baseplate: x in [x0, x0+L_b], y in [0, t_b], z in [0, W_b]
    base_tag = occ.addBox(x0, 0.0, 0.0, L_b, t_b, W_b)

    # 2. Staggered 3x3 cylindrical pins extruded upward from y = t_b to y = t_b + H_p
    x_first_row = x0 + 0.5 * (L_b - (n_rows - 1) * S_L)
    z_center = 0.5 * W_b

    pin_tags = []
    for r in range(n_rows):
        px = x_first_row + r * S_L
        stagger_offset = (0.25 * S_T) if (r % 2 == 1) else (-0.25 * S_T)
        for c in range(n_cols):
            pz = z_center + (c - 1) * S_T + stagger_offset
            cyl = occ.addCylinder(px, t_b, pz, 0.0, H_p, 0.0, R)
            pin_tags.append((3, cyl))

    # Fuse baseplate and 9 pins into a single watertight Copper solid volume
    solid_fused, _ = occ.fuse([(3, base_tag)], pin_tags, removeObject=True, removeTool=True)
    occ.synchronize()

    # 3. Surrounding air duct: x in [0, L_duct], y in [0, H_duct], z in [0, W_duct]
    duct_tag = occ.addBox(0.0, 0.0, 0.0, L_duct, H_duct, W_duct)

    # BooleanFragments creates a 100% conformal interface between fluid and solid
    frag_out, frag_map = occ.fragment([(3, duct_tag)], solid_fused, removeObject=True, removeTool=True)
    occ.synchronize()

    solid_vols = [tag for (_, tag) in frag_map[1]]
    all_vols = [tag for (dim, tag) in frag_out if dim == 3]
    fluid_vols = [v for v in all_vols if v not in solid_vols]

    gmsh.model.addPhysicalGroup(3, fluid_vols, name="fluid")
    gmsh.model.addPhysicalGroup(3, solid_vols, name="solid")

    # Classify boundary surfaces by bounding box
    tol = 1e-5
    inlet_surfs, outlet_surfs, bottom_heat_surfs, outer_wall_surfs = [], [], [], []
    all_surfs = gmsh.model.getEntities(dim=2)

    for _, s_tag in all_surfs:
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, s_tag)
        if abs(xmin - 0.0) < tol and abs(xmax - 0.0) < tol:
            inlet_surfs.append(s_tag)
        elif abs(xmin - L_duct) < tol and abs(xmax - L_duct) < tol:
            outlet_surfs.append(s_tag)
        elif abs(ymin - 0.0) < tol and abs(ymax - 0.0) < tol and (xmin >= x0 - tol) and (xmax <= x0 + L_b + tol):
            bottom_heat_surfs.append(s_tag)
        elif (
            abs(ymin - 0.0) < tol
            or abs(ymax - H_duct) < tol
            or abs(zmin - 0.0) < tol
            or abs(zmax - W_duct) < tol
        ):
            outer_wall_surfs.append(s_tag)

    gmsh.model.addPhysicalGroup(2, inlet_surfs, name="inlet")
    gmsh.model.addPhysicalGroup(2, outlet_surfs, name="outlet")
    gmsh.model.addPhysicalGroup(2, bottom_heat_surfs, name="base_heated")
    gmsh.model.addPhysicalGroup(2, outer_wall_surfs, name="duct_walls")

    # Local mesh refinement around the pin-fin heat sink zone
    box_field = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(box_field, "VIn", 0.0014 * mesh_scale)
    gmsh.model.mesh.field.setNumber(box_field, "VOut", 0.0038 * mesh_scale)
    gmsh.model.mesh.field.setNumber(box_field, "XMin", x0 - 0.012)
    gmsh.model.mesh.field.setNumber(box_field, "XMax", x0 + L_b + 0.025)
    gmsh.model.mesh.field.setNumber(box_field, "YMin", 0.0)
    gmsh.model.mesh.field.setNumber(box_field, "YMax", t_b + H_p + 0.004)
    gmsh.model.mesh.field.setNumber(box_field, "ZMin", 0.0)
    gmsh.model.mesh.field.setNumber(box_field, "ZMax", W_duct)
    gmsh.model.mesh.field.setAsBackgroundMesh(box_field)

    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.model.mesh.generate(3)

    msh_path = out_dir / "cht_regions.msh"
    gmsh.write(str(msh_path))
    gmsh.finalize()
    print(f"Generated conformal multi-region mesh: {msh_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    # mesh_scale=1.15 keeps CPU runtime brisk (~2-4 min) on Lemur Pro; use 0.85 for dense production mesh
    build_conformal_cht_mesh(cfg, root / "cases" / "tier2_cht", mesh_scale=1.15)