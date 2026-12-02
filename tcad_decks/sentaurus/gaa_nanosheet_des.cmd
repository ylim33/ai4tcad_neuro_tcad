* ==============================================================================
* Synopsys Sentaurus Device (SDevice) Deck
* Physics: Coupled Poisson + Drift-Diffusion + Density-Gradient Quantum
*          Confinement (eQuantumPotential) + Philips Unified Mobility +
*          Caughey-Thomas Velocity Saturation + Band-to-Band Tunneling (Hurkx)
* Sweeps : Transfer Id-Vgs (Vds = 0.05V & 0.70V) for AI-TCAD Training & DTCO
* ==============================================================================

File {
    Grid      = "n_gaa_nanosheet_msh.tdr"
    Parameter = "sdevice.par"
    Plot      = "n_gaa_nanosheet_des.tdr"
    Current   = "n_gaa_nanosheet_des.plt"
    Output    = "n_gaa_nanosheet_des.log"
}

Electrode {
    { Name="source" Voltage=0.0 }
    { Name="drain"  Voltage=0.0 }
    { Name="gate"   Voltage=0.0 Workfunction=4.48 }
}

Physics {
    Temperature = 300
    Fermi
    EffectiveIntrinsicDensity( OldSlotboom )

    * Quantum Confinement Correction for Ultra-Thin 5-7 nm Si Nanosheet
    eQuantumPotential( AutoOrientation )

    Mobility(
        PhuMob
        Enormal( Lombardi )
        HighFieldSaturation( GradQuasiFermi )
    )

    Recombination(
        SRH( DopingDependence )
        Auger
        Band2Band( Model = Hurkx )
    )
}

Plot {
    eDensity hDensity
    TotalCurrent/Vector eCurrent/Vector hCurrent/Vector
    ElectricField/Vector Potential SpaceCharge
    Doping DonorConcentration AcceptorConcentration
    eMobility hMobility eVelocity
    eQuantumPotential ConductionBandEnergy ValenceBandEnergy
}

Math {
    Extrapolate
    Derivatives
    RelErrControl
    Digits        = 5
    ErrRef(electron) = 1e8
    ErrRef(hole)     = 1e8
    Iterations    = 25
    Notdamped     = 50
    Method        = ILS(set=5)
    Number_of_Threads = 4
}

Solve {
    * 1. Thermal Equilibrium (Poisson + Density-Gradient)
    Coupled( Iterations=100 LineSearchDamping=1e-4 ) { Poisson eQuantumPotential }
    Coupled { Poisson Electron Hole eQuantumPotential }

    * 2. Ramp Drain to Low Vds = 0.05 V (Linear Regime)
    Quasistationary(
        InitialStep=0.1 MaxStep=0.25 MinStep=1e-5
        Goal { Name="drain" Voltage=0.05 }
    ) { Coupled { Poisson Electron Hole eQuantumPotential } }
    Save( FilePrefix="n_vds005" )

    * 3. Low-Vds Transfer Sweep: Vgs = 0.0 -> 0.80 V
    NewCurrentFile="idvgs_vds005_"
    Quasistationary(
        InitialStep=0.02 MaxStep=0.05 MinStep=1e-5
        Goal { Name="gate" Voltage=0.80 }
    ) { Coupled { Poisson Electron Hole eQuantumPotential } }

    * 4. Reload Equilibrium, Ramp Drain to High Vds = 0.70 V (Saturation Regime)
    Load( FilePrefix="n_vds005" )
    Quasistationary(
        InitialStep=0.05 MaxStep=0.10 MinStep=1e-5
        Goal { Name="drain" Voltage=0.70 }
    ) { Coupled { Poisson Electron Hole eQuantumPotential } }

    * 5. High-Vds Transfer Sweep: Vgs = 0.0 -> 0.80 V (saves 2D TDR snapshots for PI-FNO)
    NewCurrentFile="idvgs_vds070_"
    Quasistationary(
        InitialStep=0.02 MaxStep=0.05 MinStep=1e-5
        Goal { Name="gate" Voltage=0.80 }
    ) {
        Coupled { Poisson Electron Hole eQuantumPotential }
        Plot( FilePrefix="n_pifno_snap" Time=(0.0; 0.25; 0.50; 0.75; 1.0) NoOverwrite )
    }
}
