from pathlib import Path
import yaml


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def generate_openfoam_cht_case(cfg: dict, case_dir: Path) -> None:
    f = cfg["fluid"]
    s = cfg["solid"]
    q_flux = float(cfg["loads"]["base_heat_flux_w_m2"])
    u_in = float(f["inlet_velocity_m_s"])
    T_in = float(f["inlet_temp_k"])
    D = float(cfg["geometry"]["pin_diameter_m"])

    # Turbulent inlet estimates (I = 5%, length scale l = 0.07 * D)
    I_turb = 0.05
    k_in = 1.5 * (u_in * I_turb) ** 2
    l_mix = 0.07 * D
    omega_in = math.sqrt(k_in) / (0.09**0.25 * l_mix)

    # 1. Root controlDict for OpenFOAM v2606 foamMultiRun
    write_file(
        case_dir / "system" / "controlDict",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}

application     foamMultiRun;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         600;
deltaT          1;
writeControl    timeStep;
writeInterval   200;
purgeWrite      2;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

regionSolvers
{
    fluid           fluid;
    solid           solid;
}
""",
    )

    write_file(
        case_dir / "constant" / "regionProperties",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      regionProperties;
}

regions
(
    fluid       (fluid)
    solid       (solid)
);
""",
    )

    write_file(
        case_dir / "system" / "fvSchemes",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}
""",
    )

    write_file(
        case_dir / "system" / "fvSolution",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
""",
    )

    # 2. Fluid region configuration (Air, k-omega SST, steady compressible/buoyant)
    write_file(
        case_dir / "constant" / "fluid" / "physicalProperties",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      physicalProperties;
}}

thermoType
{{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight   28.96;
    }}
    thermodynamics
    {{
        Cp          {f['specific_heat_j_kgk']};
        Hf          0;
    }}
    transport
    {{
        mu          {float(f['density_kg_m3']) * float(f['kinematic_viscosity_m2_s']):.6e};
        Pr          {f['prandtl']};
    }}
}}
""",
    )

    write_file(
        case_dir / "constant" / "fluid" / "momentumTransport",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      momentumTransport;
}

simulationType  RAS;

RAS
{
    model           kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
""",
    )

    write_file(
        case_dir / "constant" / "fluid" / "g",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       uniformDimensionedVectorField;
    object      g;
}

dimensions      [0 1 -2 0 0 0 0];
value           (0 0 0);
""",
    )

    write_file(
        case_dir / "constant" / "fluid" / "p_rghRef",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      p_rghRef;
}

pRefCell        0;
pRefValue       101325;
""",
    )

    write_file(
        case_dir / "system" / "fluid" / "fvSchemes",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}

ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1.0;
}

divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,h)      bounded Gauss linearUpwind default;
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div(phi,K)      bounded Gauss linear;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method          meshWave;
}
""",
    )

    write_file(
        case_dir / "system" / "fluid" / "fvSolution",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}

solvers
{
    p_rgh
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
    }

    "(U|h|k|omega)"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-7;
        relTol          0.01;
    }
}

SIMPLE
{
    momentumPredictor yes;
    nNonOrthogonalCorrectors 1;
    pRefCell        0;
    pRefValue       101325;

    residualControl
    {
        p_rgh           1e-4;
        U               1e-5;
        h               1e-5;
        "(k|omega)"     1e-4;
    }
}

relaxationFactors
{
    fields
    {
        rho             1.0;
        p_rgh           0.3;
    }
    equations
    {
        U               0.7;
        h               0.7;
        k               0.5;
        omega           0.5;
    }
}
""",
    )

    # 3. Solid region configuration (Copper C11000)
    write_file(
        case_dir / "constant" / "solid" / "physicalProperties",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      physicalProperties;
}}

thermoType
{{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight   63.546;
    }}
    transport
    {{
        kappa       {s['thermal_conductivity_w_mk']};
    }}
    thermodynamics
    {{
        Hf          0;
        Cp          {s['specific_heat_j_kgk']};
    }}
    equationOfState
    {{
        rho         {s['density_kg_m3']};
    }}
}}
""",
    )

    write_file(
        case_dir / "system" / "solid" / "fvSchemes",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}

ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default         none;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}
""",
    )

    write_file(
        case_dir / "system" / "solid" / "fvSolution",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}

solvers
{
    h
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-8;
        relTol          0.01;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 1;
}

relaxationFactors
{
    equations
    {
        h               0.9;
    }
}
""",
    )

    # 4. Initial & Boundary Fields (0/fluid and 0/solid)
    write_file(
        case_dir / "0" / "fluid" / "U",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}

dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({u_in} 0 0);

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform ({u_in} 0 0);
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform (0 0 0);
        value           uniform ({u_in} 0 0);
    }}
    duct_walls
    {{
        type            noSlip;
    }}
    fluid_to_solid
    {{
        type            noSlip;
    }}
}}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "p_rgh",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p_rgh;
}

dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 101325;

boundaryField
{
    inlet
    {
        type            fixedFluxPressure;
        value           uniform 101325;
    }
    outlet
    {
        type            fixedValue;
        value           uniform 101325;
    }
    duct_walls
    {
        type            fixedFluxPressure;
        value           uniform 101325;
    }
    fluid_to_solid
    {
        type            fixedFluxPressure;
        value           uniform 101325;
    }
}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "p",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}

dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 101325;

boundaryField
{
    ".*"
    {
        type            calculated;
        value           uniform 101325;
    }
}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "T",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      T;
}}

dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_in};

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {T_in};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {T_in};
        value           uniform {T_in};
    }}
    duct_walls
    {{
        type            zeroGradient;
    }}
    fluid_to_solid
    {{
        type            compressible::turbulentTemperatureCoupledBaffleMixed;
        Tnbr            T;
        value           uniform {T_in};
    }}
}}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "k",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      k;
}}

dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_in:.6f};

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {k_in:.6f};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {k_in:.6f};
        value           uniform {k_in:.6f};
    }}
    duct_walls
    {{
        type            kqRWallFunction;
        value           uniform {k_in:.6f};
    }}
    fluid_to_solid
    {{
        type            kqRWallFunction;
        value           uniform {k_in:.6f};
    }}
}}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "omega",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      omega;
}}

dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_in:.4f};

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {omega_in:.4f};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {omega_in:.4f};
        value           uniform {omega_in:.4f};
    }}
    duct_walls
    {{
        type            omegaWallFunction;
        value           uniform {omega_in:.4f};
    }}
    fluid_to_solid
    {{
        type            omegaWallFunction;
        value           uniform {omega_in:.4f};
    }}
}}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "nut",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      nut;
}

dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            calculated;
        value           uniform 0;
    }
    outlet
    {
        type            calculated;
        value           uniform 0;
    }
    duct_walls
    {
        type            nutkWallFunction;
        value           uniform 0;
    }
    fluid_to_solid
    {
        type            nutkWallFunction;
        value           uniform 0;
    }
}
""",
    )

    write_file(
        case_dir / "0" / "fluid" / "alphat",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      alphat;
}

dimensions      [1 -1 -1 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            calculated;
        value           uniform 0;
    }
    outlet
    {
        type            calculated;
        value           uniform 0;
    }
    duct_walls
    {
        type            compressible::alphatWallFunction;
        Prt             0.85;
        value           uniform 0;
    }
    fluid_to_solid
    {
        type            compressible::alphatWallFunction;
        Prt             0.85;
        value           uniform 0;
    }
}
""",
    )

    # Solid 0/solid/T with bottom uniform heat flux q'' = 45,000 W/m^2
    write_file(
        case_dir / "0" / "solid" / "T",
        f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      T;
}}

dimensions      [0 0 0 1 0 0 0];
internalField   uniform 325.0;

boundaryField
{{
    base_heated
    {{
        type            externalWallHeatFluxTemperature;
        mode            flux;
        q               uniform {q_flux};
        kappaMethod     solidThermo;
        value           uniform 335.0;
    }}
    duct_walls
    {{
        type            zeroGradient;
    }}
    solid_to_fluid
    {{
        type            compressible::turbulentTemperatureCoupledBaffleMixed;
        Tnbr            T;
        value           uniform 330.0;
    }}
}}
""",
    )

    write_file(
        case_dir / "system" / "decomposeParDict",
        """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}

numberOfSubdomains 4;
method          scotch;
""",
    )

    run_script = case_dir / "run_cht.sh"
    write_file(
        run_script,
        """#!/usr/bin/env bash
set -e
gmshToFoam cht_regions.msh
splitMeshRegions -cellZones -overwrite
foamMultiRun > log.foamMultiRun 2>&1
""",
    )
    run_script.chmod(0o755)
    print(f"Generated OpenFOAM v2606 CHT case at: {case_dir}")


if __name__ == "__main__":
    import math

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    generate_openfoam_cht_case(cfg, root / "cases" / "tier2_cht")