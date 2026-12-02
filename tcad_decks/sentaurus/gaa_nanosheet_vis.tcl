# ==============================================================================
# Synopsys Sentaurus Visual (SVisual) Tcl Extraction Script
# Extracts Vth, SS, DIBL, Ion, Ioff, Ion/Ioff from SDevice .plt files
# and exports clean CSV tables directly consumable by NeuroTCAD AI modules.
# ==============================================================================

load_library extract

set plt_lo "idvgs_vds005_n_gaa_nanosheet_des.plt"
set plt_hi "idvgs_vds070_n_gaa_nanosheet_des.plt"

load_file $plt_lo -name PLT_LO
load_file $plt_hi -name PLT_HI

set vgs_lo [get_variable_data "gate OuterVoltage"    -dataset PLT_LO]
set id_lo  [get_variable_data "drain TotalCurrent"   -dataset PLT_LO]
set vgs_hi [get_variable_data "gate OuterVoltage"    -dataset PLT_HI]
set id_hi  [get_variable_data "drain TotalCurrent"   -dataset PLT_HI]

# Constant-current Vth extraction at 1.0 uA/um (1e-6 A/um)
ext::ExtractVti -out Vth_lo -name "Vth_lin" -v $vgs_lo -i $id_lo -io 1.0e-6
ext::ExtractVti -out Vth_hi -name "Vth_sat" -v $vgs_hi -i $id_hi -io 1.0e-6

# Subthreshold Swing SS [mV/dec] and DIBL [mV/V]
ext::ExtractSS  -out SS_sat -name "SS_sat"  -v $vgs_hi -i $id_hi -vo 0.15
set DIBL [expr {($Vth_lo - $Vth_hi) / (0.70 - 0.05) * 1000.0}]

set Ion  [lindex $id_hi end]
set Ioff [lindex $id_hi 0]
set Ratio [expr {$Ion / ($Ioff + 1e-30)}]

puts "DOE: Vth_sat $Vth_hi"
puts "DOE: SS_sat  $SS_sat"
puts "DOE: DIBL    $DIBL"
puts "DOE: Ion     $Ion"
puts "DOE: Ioff    $Ioff"
puts "DOE: Ratio   $Ratio"

# Export curves to CSV for NeuroTCAD PI-FNO / Neural-BSIM training
export_variables { "gate OuterVoltage" "drain TotalCurrent" } \
                 -dataset PLT_HI -filename "sdevice_idvgs_sat.csv" -overwrite
exit
