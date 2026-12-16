# Optional stand-alone follow-up to the PREPLACEMENT timing reports only.
# Keep diagnostics and alternative I/O budgets out of the paired-flow logs.
set design $::env(ASIC_CASE)
if {$design ni {linked cached}} {error "Expected linked or cached"}
set platform results/asic/platform
read_lef $platform/lef/NangateOpenCellLibrary.tech.lef
read_lef $platform/lef/NangateOpenCellLibrary.macro.mod.lef
read_lef $platform/lef/fakeram45_32x64.lef
read_liberty $platform/lib/NangateOpenCellLibrary_typical.lib
read_liberty $platform/lib/fakeram45_32x64.lib
read_verilog results/asic/$design.v
link_design ${design}_array
read_sdc experimental/asic/constraints.sdc
puts "ASIC_CONSTANT_CHECK $design"
check_setup -unconstrained_endpoints -verbose
puts "ASIC_CONSTANT_END $design"
# A stricter interface allocates more delay to the external driver/consumer.
# These max-delay sweeps preserve min delay, slew, output load, uncertainty
# and the 6 ns clock. Include explicit input and output path reports.
foreach budget {0.60 0.90 1.20} {
    set_input_delay -max $budget -clock core [all_inputs -no_clock]
    set_output_delay -max $budget -clock core [all_outputs]
    puts "ASIC_IO_SENSITIVITY $design $budget"
    report_worst_slack -max -digits 4
    report_worst_slack -min -digits 4
    report_checks -from [all_inputs -no_clock] -path_delay max -digits 4
    report_checks -to [all_outputs] -path_delay max -digits 4
    flush stdout
}
