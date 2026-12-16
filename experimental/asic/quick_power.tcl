# Independent unplaced, uniform-activity sensitivity for OpenSTA. Run in
# its own process. Global activity overrides per-port annotations.
set tops [dict create linked linked_array cached cached_array banked banked_array \
          rolling cached_roll paired cached_pair]
set design $::env(ASIC_CASE)
set top [dict get $tops $design]
set platform results/asic/platform
puts "ASIC_GLOBAL_START $design $top 0.10"
read_lef $platform/lef/NangateOpenCellLibrary.tech.lef
read_lef $platform/lef/NangateOpenCellLibrary.macro.mod.lef
read_lef $platform/lef/fakeram45_32x64.lef
read_liberty $platform/lib/NangateOpenCellLibrary_typical.lib
read_liberty $platform/lib/fakeram45_32x64.lib
read_verilog results/asic/$design.v
link_design $top
read_sdc experimental/asic/constraints.sdc
check_setup
puts "ASIC_GLOBAL_TIMING $design"
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
set_power_activity -global -activity 0.10 -duty 0.50
puts "ASIC_GLOBAL_POWER $design"
flush stdout
report_power -digits 6
puts "ASIC_GLOBAL_DONE $design"
flush stdout
