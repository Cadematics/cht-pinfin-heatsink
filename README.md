# Staggered 3x3 Copper Pin-Fin Heat Sink — Multi-Fidelity CHT & Thermo-Mechanical Pipeline

A four-tier engineering simulation and design-space surrogate pipeline evaluating **conjugate heat transfer (CHT)** and **thermo-mechanical structural response** (thermal resistance $R_{\text{th}}$, upward baseplate dome bow $\delta_y$, and clamped-edge von Mises stress $\sigma_{\text{vm}}$) for a staggered $3 \times 3$ Copper C11000 pin-fin heat sink in an air duct on a CPU workstation.

## Architecture & Simulation Tiers

1. **Tier 1 — Analytical Baseline (`src/tier1_analytical.py`)**
   - Estimates convective heat transfer, fin efficiency, pressure drop, thermal dome bow, and clamped stress from analytical correlations as a fast first-order check (`results/tier1_analytical.json`).
2. **Tier 2 — Conjugate Heat Transfer (`chtMultiRegionSimpleFoam`, OpenFOAM v2606)**
   - Splits the fluid (`air`) and solid (`Copper C11000` $90 \times 60 \times 5\text{ mm}$ baseplate with staggered $3 \times 3$ pin fins) regions (`splitMeshRegions -cellZones -overwrite`), couples wall heat transfer (`compressible::turbulentTemperatureRadCoupledMixed`), and solves steady multi-region flow and heat transfer (`cases/tier2_cht`).
3. **Tier 3 — Thermo-Mechanical Structural Analysis (`src/tier3_thermomech_ccx.py`, Gmsh + CalculiX 2.21)**
   - Extracts solid temperature bounds from the latest OpenFOAM time step (`<time>/solid/T`), generates a solid `C3D10` / `C3D4` mesh in Gmsh with Jacobian orientation/mid-edge checks, applies clamped perimeter constraints (`NCLAMP`) and `*TEMPERATURE` thermal expansion (`*EXPANSION`, `ZERO=298.15`), and solves static thermo-elasticity in `ccx` (`results/tier3_thermomech_ccx.json`).
4. **Tier 4 — PyTorch Surrogate & ONNX Export (`src/tier4_surrogate.py`)**
   - Trains a PyTorch MLP over operating and geometry parameters $(u_{\text{in}}, D, S_L, S_T)$ to predict $R_{\text{th}}$, $\Delta P$, dome bow $\delta_y$, and max von Mises stress $\sigma_{\text{vm}}$, exports `results/pinfin_surrogate.onnx`, and evaluates Pareto trade-off candidates (`results/tier4_surrogate.json`).

## Cross-Tier Benchmark Summary

| Fidelity Tier | Thermal Resistance $R_{\text{th}}$ | Upward Dome Bow $\delta_y$ | Max Clamped Stress $\sigma_{\text{vm}}$ | Key Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 1 (Analytical)** | `0.4829 K/W` | `61.54 µm` | `341.54 MPa` | Conservative lumped/correlation baseline |
| **Tier 2 + 3 (`t = 400` + `ccx`)** | `0.1430 K/W` | `24.70 µm` | `121.39 MPa` | Mean solid `T = 332.91 K` (`327.06–335.83 K` range) |
| **Tier 4 (PyTorch/ONNX Optimum)** | `0.0965 K/W` | `102.75 µm` | `195.06 MPa` | At $u_{\text{in}} = 8.0\text{ m/s}$, $D = 10.5\text{ mm}$, $S_L = 18.0\text{ mm}$, $S_T = 15.0\text{ mm}$ |

Benchmark comparison artifacts are saved to `results/cross_tier_comparison.json` and `results/cross_tier_benchmark.png`.

## Running the Pipeline

```bash
# 1. Source OpenFOAM v2606 environment
source /usr/lib/openfoam/openfoam2606/etc/bashrc

# 2. Run Tier 3 thermo-mechanical structural solve (uses latest OpenFOAM solid/T)
python3 src/tier3_thermomech_ccx.py

# 3. Train & export Tier 4 PyTorch/ONNX surrogate
python3 src/tier4_surrogate.py

# 4. Parse .frd metrics and generate cross-tier comparison JSON & chart
MPLBACKEND=Agg python3 src/compare_tiers.py
