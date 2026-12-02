# ==============================================================================
# Synopsys Sentaurus Process (SProcess) Deck
# Device: Advanced-Node 3-Stack GAA Nanosheet n-MOSFET (Si/SiGe Superlattice)
# Flow  : Epi Stack -> Fin Etch -> Dummy Gate -> Inner Spacer -> S/D Epi + RTA
#         -> SiGe Selective Release -> High-k HfO2 / TiN HKMG Replacement
# Part of NeuroTCAD AI-DTCO Framework
# ==============================================================================

math coord.ucs

# --- Parametric Design Variables (driven by NeuroTCAD AI Inverse Optimizer) ---
set Lg      0.024    ;# Gate length [um] (24 nm)
set Tsi     0.007    ;# Silicon nanosheet thickness [um] (7 nm)
set Tsige   0.008    ;# Sacrificial SiGe thickness [um] (8 nm)
set Tox     0.0022   ;# High-k HfO2 thickness [um] (2.2 nm)
set Lsp     0.006    ;# Inner spacer length [um] (6 nm)
set Nsd     1.0e20   ;# n+ S/D arsenic/phosphorus doping [cm^-3]
set Nch     1.0e16   ;# Channel boron doping [cm^-3]

set Ltot    [expr {$Lg + 2.0*$Lsp + 0.024}]
set Xhalf   [expr {$Ltot / 2.0}]

# --- 1. Mesh & Substrate Initialization ---
line x location=0.0             spacing=0.001 tag=Top
line x location=0.060           spacing=0.005 tag=Bot
line y location=-$Xhalf         spacing=0.0015 tag=Left
line y location=+$Xhalf         spacing=0.0015 tag=Right

region Silicon xlo=Top xhi=Bot ylo=Left yhi=Right
init concentration=$Nch field=Boron wafer.orient=100 slice.angle=0

# --- 2. Epitaxial SiGe / Si Nanosheet Superlattice Growth ---
deposit material= {SiGe} type=isotropic time=1 rate= {$Tsige} \
        SiGe.xMole=0.30 Boron concentration=$Nch
deposit material= {Silicon} type=isotropic time=1 rate= {$Tsi} \
        Boron concentration=$Nch
deposit material= {SiGe} type=isotropic time=1 rate= {$Tsige} \
        SiGe.xMole=0.30 Boron concentration=$Nch

# --- 3. Dummy Poly-Si Gate & Nitride Spacer Patterning ---
mask name=GateMask left=[expr {-$Lg/2.0}] right=[expr {$Lg/2.0}]
deposit material= {PolySilicon} type=isotropic time=1 rate= {0.020}
etch    material= {PolySilicon} type=anisotropic time=1 rate= {0.025} mask=GateMask

deposit material= {Nitride} type=isotropic time=1 rate= {$Lsp}
etch    material= {Nitride} type=anisotropic time=1 rate= {0.025}

# --- 4. Source/Drain Recess, n+ Epi Growth & Millisecond Spike RTA ---
mask name=SDMask left=[expr {-($Lg/2.0 + $Lsp)}] right=[expr {$Lg/2.0 + $Lsp}] negative
etch material= {Silicon SiGe} type=anisotropic time=1 rate= {0.025} mask=SDMask

deposit material= {Silicon} type=isotropic time=1 rate= {0.024} \
        Phosphorus concentration=$Nsd mask=SDMask

# Millisecond Laser Spike Anneal (LSA) for ultra-shallow junctions
diffuse temperature=1050 time=0.0015<s> Phosphorus.FullCPL

# --- 5. Replacement Metal Gate (RMG): SiGe Selective Release & HfO2/TiN Fill ---
etch material= {PolySilicon} type=isotropic time=1 rate= {0.030}
etch material= {SiGe}        type=isotropic time=1 rate= {0.040}

# Conformal ALD High-k HfO2 + Workfunction Metal TiN Wrap-Around
deposit material= {HfO2} type=isotropic time=1 rate= {$Tox}
deposit material= {TiN}  type=isotropic time=1 rate= {0.010}

# --- 6. Contact Definition & Remeshing for SDevice ---
contact name=gate   box TiN     xlo=-0.05 xhi=0.05 ylo=[expr {-$Lg/2.0}] yhi=[expr {$Lg/2.0}]
contact name=source box Silicon xlo=-0.05 xhi=0.05 ylo=-$Xhalf yhi=[expr {-$Xhalf + 0.003}]
contact name=drain  box Silicon xlo=-0.05 xhi=0.05 ylo=[expr {$Xhalf - 0.003}] yhi=$Xhalf

refinebox name=ChannelRefine min= {-0.035 [expr {-$Lg/2.0 - 0.004}]} \
                             max= {0.010  [expr {$Lg/2.0 + 0.004}]} \
                             xrefine= {0.0005} yrefine= {0.0008} all
grid remesh

struct tdr=n_gaa_nanosheet_fps
exit
