# Standalone OpenROAD. Run from the checkout root with ASIC_CASE set.
set here experimental/asic
set base results/asic
set platform $base/platform
set cases [dict create linked linked_array cached cached_array banked banked_array carry0 carry_loop carry2 carry_loop \
           rolling cached_roll paired cached_pair rolling2 cached_many_roll paired2 cached_many direct cached_direct \
           gated_rolling cached_roll gated_direct cached_direct \
           fused cached_cluster_fused dual_fused dual_fused gated_fused cached_cluster_fused gated_dual_fused dual_fused \
           compact cached_compact dual16 compact_dual16 compact_direct cached_compact_direct gated_compact_direct cached_compact_direct compact_swap cached_compact_swap gated_compact_swap cached_compact_swap gated_compact cached_compact gated_dual16 compact_dual16 \
           cluster cached_cluster dual cached_dual overlap cached_cluster_overlap \
           gated_cluster cached_cluster gated_dual cached_dual gated_overlap cached_cluster_overlap \
           score4 wave_array stripe4 wave_array lean4 wave_array linked_smoke linked_array cached_smoke cached_array probe flow_probe]
if {![info exists ::env(ASIC_CASE)]} {error "Set ASIC_CASE to one of [dict keys $cases]"}
set design $::env(ASIC_CASE)
set kv_pair [expr {$design in {kvphy kvbase kvfast kvfastbase}}]
if {$kv_pair} {dict set cases $design $design}
dict set cases paged_wave paged_wave
dict set cases paged_overlap paged_overlap
dict set cases expanded_cache expanded_cache
set variant [regsub {^core1050_} $design {}]
set top [dict get $cases [regsub {^cg_} $variant {}]]
set stop power
if {[info exists ::env(ASIC_STOP)]} {set stop $::env(ASIC_STOP)}
if {$stop ni {load floorplan place cts global route power}} {error "Unknown ASIC_STOP"}
set out $base/runs/$design
file mkdir $out
set netlist $base/$design.v
if {[info exists ::env(ASIC_PHYSICAL_INPUT)]} {set netlist $base/$design-physical.v}
set side 840
if {$kv_pair} {set side 1440}
if {$variant ne $design} {set side 1050}
if {[string match *_smoke $design]} {set side 490}
if {$design eq "probe"} {set netlist $here/probe.v; set side 168}
set die [expr {$side+20}]
set high [expr {$side+10}]
set ::env(TAP_CELL_NAME) TAPCELL_X1
set ::env(MIN_ROUTING_LAYER) metal2
set ::env(MIN_CLK_ROUTING_LAYER) metal4
set ::env(MAX_ROUTING_LAYER) metal10
set ::env(PLATFORM_DIR) $platform
proc milestone {stage} {
    global design out stop
    puts "ASIC_STAGE $design $stage"
    flush stdout
    if {$stage eq $stop} {
        if {$stage ne "load"} {
            write_def $out/$stage.def
            write_db $out/$stage.odb
        }
        puts "ASIC_DONE $design $stage"
        exit
    }
}
proc early_power {stage} {
    puts "ASIC_EARLY_TIMING $stage"
    report_worst_slack -max -digits 4
    report_worst_slack -min -digits 4
    if {[info exists ::env(ASIC_SKIP_EARLY_POWER)] && $::env(ASIC_SKIP_EARLY_POWER)} {
        flush stdout
        return
    }
    set_power_activity -input -activity 0.10 -duty 0.5
    set_power_activity -input_port reset -activity 0.0 -duty 0.0
    puts "ASIC_EARLY_POWER $stage 0.10"
    report_power -digits 6
    flush stdout
}
puts "ASIC_START $design $top $side $stop"
read_lef $platform/lef/NangateOpenCellLibrary.tech.lef
read_lef $platform/lef/NangateOpenCellLibrary.macro.mod.lef
read_lef $platform/lef/fakeram45_32x64.lef
read_liberty $platform/lib/NangateOpenCellLibrary_typical.lib
read_liberty $platform/lib/fakeram45_32x64.lib
read_verilog $netlist
link_design $top
if {$kv_pair} {
    set f [open $here/constraints.sdc r]
    set text [read $f]
    close $f
    if {[regsub -all -- {-period 6\.0 } $text "-period 12.0 " text]!=1} {error "Expected one clock"}
    set f [open $out/kv.sdc w]
    puts -nonewline $f $text
    close $f
    read_sdc $out/kv.sdc
} else {
    read_sdc $here/constraints.sdc
}
set dbblock [ord::get_db_block]
set banks {}
foreach inst [$dbblock getInsts] {
    if {[[$inst getMaster] getName] eq "fakeram45_32x64"} {
        lappend banks [$inst getName]
    }
}
set banks [lsort -dictionary $banks]
puts "ASIC_INSTANCES [llength [$dbblock getInsts]] BANKS [llength $banks]"
if {![llength $banks]} {error "Missing SRAM macros"}
check_setup
early_power unplaced_no_wire
milestone load

initialize_floorplan -site FreePDK45_38x28_10R_NP_162NW_34O \
   -die_area [list 0 0 $die $die] -core_area [list 10 10 $high $high]
source $platform/make_tracks.tcl
source $platform/setRC.tcl
source $platform/fastroute.tcl
if {$design eq "cg_expanded_cache"} {
    # Alternate congestion recovery. Reserve less capacity when drawing
    # global guides. Detailed routing still enforces the original tech LEF.
    set_global_routing_layer_adjustment metal2-metal3 0.30
    set_global_routing_layer_adjustment metal4-$::env(MAX_ROUTING_LAYER) 0.10
}
# Place 36.86 x 62 um banks down both sides, access pins facing inward.
set num_banks [llength $banks]
set cols [expr {max(2,2*int(ceil(0.5*$num_banks/($side/70))))}]
if {$cols*108>$side && $num_banks>2} {error "Too many banks for the common floorplan"}
set index 0
foreach bank $banks {
    set column [expr {$index%$cols}]
    set per_col [expr {($num_banks+$cols-1-$column)/$cols}]
    set inset [expr {108*($column/2)}]
    set x [expr {$index%2 ? $high-78.0-$inset : 50.0+$inset}]
    set y [expr {10.0+($index/$cols+0.5)*$side/$per_col-31.0}]
    set orient [expr {$index%2 ? "R0" : "MY"}]
    puts "ASIC_BANK $index $x $y $orient $bank"
    if {[llength [info commands place_macro]]} {
        place_macro -macro_name $bank -location [list $x $y] -orientation $orient
    } else {
        # Older releases expose OpenDB without the place_macro Tcl command.
        set ram [$dbblock findInst $bank]
        set units [$dbblock getDbUnitsPerMicron]
        $ram setOrient $orient
        set snap_y [expr {0.035+0.14*round(($y-0.035)/0.14)}]
        $ram setLocation [expr {round($x*$units)}] [expr {round($snap_y*$units)}]
        $ram setPlacementStatus FIRM
    }
    incr index
}
source $platform/tapcell.tcl
source $platform/global_connect.tcl
global_connect
source $platform/grid_strategy-M1-M4-M7.tcl
pdngen
milestone floorplan

place_pins -random -hor_layers metal5 -ver_layers metal6
if {$kv_pair} {
    global_placement -density 0.43
} elseif {$design eq "probe"} {
    global_placement -density 0.56 -overflow 0.40
} elseif {$design eq "cg_expanded_cache"} {
    # Spread the resident query/output muxes without changing the SRAM
    # placement, cell library, core outline or available routing layers.
    global_placement -density 0.46
} elseif {$side==1050} {
    global_placement -density 0.39
} else {
    global_placement -density 0.56
}
estimate_parasitics -placement
repair_design
if {$design ne "probe"} {
    repair_tie_fanout -separation 5 LOGIC0_X1/Z
    repair_tie_fanout -separation 5 LOGIC1_X1/Z
}
detailed_placement
check_placement
report_design_area
estimate_parasitics -placement
early_power placed_ideal_clock
milestone place

# The 2024 Tcl wrapper passes unset variables for -slew_steps and
# -cap_steps. Use the two underlying setters if available in that build.
if {[llength [info commands ::cts::set_slew_steps]] &&
    [llength [info commands ::cts::set_cap_steps]]} {
    ::cts::set_slew_steps 4
    ::cts::set_cap_steps 4
} else {
    configure_cts_characterization -slew_steps 4 -cap_steps 4
}
clock_tree_synthesis -root_buf BUF_X4 -buf_list BUF_X4 \
    -sink_clustering_enable -sink_clustering_max_diameter 100
if {[llength [info commands repair_clock_nets]]} {repair_clock_nets}
detailed_placement
set_propagated_clock [all_clocks]
estimate_parasitics -placement
early_power cts_before_repair
# The very small probe has more I/O than cells and hits the resizer's
# buffer limit on hold repair. Still report both setup and hold in that run.
if {$design eq "probe"} {
    repair_timing -setup
} elseif {$kv_pair || $variant in {score4 stripe4 lean4 cached rolling2} || [string match cg_* $variant]} {
    # The circulating implementation exhausted the 20 percent hold-buffer
    # limit (RSZ-0060). Keep all inserted cells in the final area report.
    # Only the resizer's stopping condition changes, never the clock or SDC.
    repair_timing -hold_margin 0.15 -setup_margin 0.08 -max_buffer_percent 45
} elseif {$design in {carry0 carry2 paired2}} {
    # Apply the same extra repair reserve to both comparison batches.
    # The 6 ns clock, uncertainties and port delays remain unchanged.
    repair_timing -hold_margin 0.15 -setup_margin 0.08
} else {
    repair_timing -hold_margin 0.045 -setup_margin 0.08
}
detailed_placement
check_placement
global_connect
report_design_area
estimate_parasitics -placement
early_power cts_placed
milestone cts

pin_access
puts "ASIC_STAGE $design pins"
flush stdout
global_route -congestion_iterations 60 -guide_file $out/route.guide
estimate_parasitics -global_routing
puts "ASIC_GLOBAL_TIMING"
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
milestone global

detailed_route -output_drc $out/drc.rpt -no_pin_access -verbose 0
set violations [detailed_route_num_drvs]
set complete [design_is_routed]
puts "ASIC_ROUTE $complete DRVS $violations"
write_verilog $out/routed.v
if {!$complete || $violations!=0} {
    write_def $out/incomplete.def
    error "Routing incomplete or DRC violations remain"
}
milestone route
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $platform/rcx_patterns.rules
write_spef $out/routed.spef
read_spef $out/routed.spef
set_propagated_clock [all_clocks]
puts "ASIC_EXTRACTED_TIMING"
report_checks -path_delay min_max -format full_clock_expanded -digits 4
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_tns -digits 4
report_check_types -max_slew -max_capacitance -max_fanout -violators
report_design_area
check_antennas
# Common activity priors, separate from any workload-specific replay.
foreach activity {0.05 0.10 0.20} {
    set_power_activity -input -activity $activity -duty 0.5
    set_power_activity -input_port reset -activity 0.0 -duty 0.0
    puts "ASIC_POWER vectorless $activity"
    report_power -digits 6
}
if {[info exists ::env(ASIC_VCD)]} {
    if {![info exists ::env(ASIC_SCOPE)]} {error "Set ASIC_SCOPE for VCD"}
    read_vcd -scope $::env(ASIC_SCOPE) $::env(ASIC_VCD)
    report_activity_annotation
    puts "ASIC_POWER annotated 0.20"
    report_power -digits 6
}
milestone power
