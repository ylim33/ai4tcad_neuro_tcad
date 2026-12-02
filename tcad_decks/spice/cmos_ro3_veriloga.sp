* ==============================================================================
* HSPICE / Ngspice / Spectre Circuit Netlist
* 3-Stage CMOS Ring Oscillator using NeuroTCAD Exported Verilog-A Compact Model
* Instantiates: outputs/neurotcad_gaa_nmos.va
* ==============================================================================

.title NeuroTCAD 3-Stage GAA Nanosheet CMOS Ring Oscillator

.hdl "../../outputs/neurotcad_gaa_nmos.va"

.param VDD = 0.75
.param CL  = 2.6f

Vdd vdd 0 DC 'VDD'

* --- 3-Stack GAA Nanosheet Standard-Cell CMOS Inverter (FO3 + BEOL Load) ---
.subckt gaa_inv in out vdd gnd
    Xn1 out in gnd neurotcad_gaa_nmos W=0.15 TYPE=1
    Xp1 out in vdd neurotcad_gaa_nmos W=0.20 TYPE=-1
    Cload out gnd 'CL'
.ends gaa_inv

* --- 3-Stage Ring Oscillator ---
X1 n3 n1 vdd 0 gaa_inv
X2 n1 n2 vdd 0 gaa_inv
X3 n2 n3 vdd 0 gaa_inv

.ic V(n1)='VDD' V(n2)=0.0 V(n3)=0.08

.tran 0.1p 100p
.measure tran T_period trig V(n1) val='VDD/2' rise=3 targ V(n1) val='VDD/2' rise=4
.measure tran F_osc    param='1.0 / T_period'
.measure tran T_stage  param='T_period / 6.0'

.end
