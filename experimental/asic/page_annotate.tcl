# Workload-specific OpenSTA activity on a fresh reimport of the routed design.
# Each invocation uses one trace. Avoid -global, which bypasses propagation.
set platform results/asic/platform
set case $::env(ASIC_CASE)
set top $::env(ASIC_TOP)
set label $::env(ASIC_LABEL)
foreach name [list $case $top $label] {
    if {![regexp {^[A-Za-z0-9_][A-Za-z0-9_.-]*$} $name]} {error "Invalid replay name"}
}
set out results/asic/runs/$case
set bridge [expr {[info exists ::env(ASIC_RAM_BRIDGE)] && $::env(ASIC_RAM_BRIDGE)}]
puts "PAGE_START $case $top $label RAM_BRIDGE $bridge"
foreach file [list $out/routed.v $out/routed.spef $out/$label.pins] {
    if {![file isfile $file] || ![file size $file]} {error "Missing replay input $file"}
}
read_lef $platform/lef/NangateOpenCellLibrary.tech.lef
read_lef $platform/lef/NangateOpenCellLibrary.macro.mod.lef
read_lef $platform/lef/fakeram45_32x64.lef
read_liberty $platform/lib/NangateOpenCellLibrary_typical.lib
set memory $platform/lib/fakeram45_32x64.lib
if {$bridge} {
    # Power-only sensitivity. The pinned Power.cc traversal excludes regClkToQ
    # edges. Reaching the read bus via CE causes user annotations to apply to
    # the SRAM outputs and their connected cones. Keep the clock arc and all
    # power tables unchanged. Never use this auxiliary view for timing closure.
    set f [open $memory r]
    set body [read $f]
    close $f
    set marker "memory_read() \{"
    if {[regexp -all {memory_read\(\)} $body]!=1 || [string first $marker $body]<0} {
        error "Unexpected memory Liberty"
    }
    set arc {
        timing() {
            related_pin : "ce_in";
            timing_type : combinational;
            timing_sense : positive_unate;
            cell_rise(scalar) { values ("0.000"); }
            cell_fall(scalar) { values ("0.000"); }
            rise_transition(scalar) { values ("0.001"); }
            fall_transition(scalar) { values ("0.001"); }
        }
        }
    set memory $out/$label.power-only.lib
    set f [open $memory w]
    puts -nonewline $f [string map [list $marker "$arc$marker"] $body]
    close $f
    puts "PAGE_AUXILIARY_VIEW Power only. Use the unmodified view for timing and vectorless comparisons."
}
read_liberty $memory
read_verilog $out/routed.v
link_design $top
set sdc experimental/asic/constraints.sdc
if {[info exists ::env(ASIC_PERIOD_NS)]} {
    set period $::env(ASIC_PERIOD_NS)
    if {![string is double -strict $period] || $period<6.0 || $period>1000} {
        error "Invalid power validation period"
    }
    set f [open $sdc r]
    set text [read $f]
    close $f
    if {[regsub -all -- {-period 6\.0 } $text "-period $period " text]!=1} {
        error "Expected one clock"
    }
    set sdc $out/$label.capped.sdc
    set f [open $sdc w]
    puts -nonewline $f $text
    close $f
    puts "PAGE_PERIOD $period"
}
read_sdc $sdc
read_spef $out/routed.spef
set_propagated_clock [all_clocks]
if {[llength [info commands report_parasitic_annotation]]} {
    report_parasitic_annotation
}
if {!$bridge} {
    puts "PAGE_REIMPORTED_TIMING"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    set_power_activity -input -activity 0.10 -duty 0.5
    set_power_activity -input_ports reset -activity 0.0 -duty 0.0
    puts "PAGE_VECTORLESS 0.10"
    report_power -digits 8
}

proc apply_activity {file} {
    set f [open $file r]
    set assigned 0
    set missing 0
    set previous ""
    foreach class {memory clock other port} {
        set counts($class) 0
        set misses($class) 0
    }
    while {[gets $f line]>=0} {
        set cols [split $line "\t"]
        if {[llength $cols]!=4} {error "Expected four activity fields at row [expr {$assigned+$missing+1}]"}
        lassign $cols name pin transitions duty
        if {![string is double -strict $transitions] || ![string is double -strict $duty]
                || !($transitions>=0 && $transitions<=2.000001 && $duty>=0 && $duty<=1.000001)} {
            error "Invalid activity for $name/$pin"
        }
        # Treat names only as data. No glob expansion or evaluation of bus bits.
        if {$name eq "@port"} {
            set class port
            set p [sta::find_pin $pin]
        } else {
            if {$name ne $previous} {
                set previous $name
                set inst [sta::find_instance $name]
                if {$inst eq "NULL" || $inst eq ""} {
                    # Literal divider or escape characters in a flat name.
                    set escaped [string map [list "\\" "\\\\" "/" "\\/"] $name]
                    set inst [sta::find_instance $escaped]
                }
                if {$inst eq "NULL" || $inst eq ""} {
                    set alt [string trimleft $name "\\"]
                    if {$alt eq $name} {set alt "\\$name"}
                    set inst [sta::find_instance $alt]
                }
            }
            if {$pin in {CK GCK clk}} {
                set class clock
            } elseif {[string match {rd_out*} $pin]} {
                set class memory
            } else {
                set class other
            }
            set p "NULL"
            if {$inst ne "NULL" && $inst ne ""} {set p [$inst find_pin $pin]}
            if {$p eq "NULL" || $p eq ""} {set p [sta::find_pin "$name/$pin"]}
        }
        if {$p eq "NULL" || $p eq ""} {
            incr missing
            incr misses($class)
            if {$missing<=12} {puts "PAGE_MISS $name $pin"}
        } else {
            sta::set_power_pin_activity $p $transitions $duty
            incr assigned
            incr counts($class)
        }
    }
    close $f
    foreach class {port memory clock other} {
        puts "PAGE_COVERAGE $class $counts($class) $misses($class)"
    }
    if {!$assigned} {error "No mapped activity pins"}
    return [list $assigned $missing]
}
lassign [apply_activity $out/$label.pins] assigned missing
puts "PAGE_ANNOTATED $case $label RAM_BRIDGE $bridge"
report_power -digits 8
set power [sta::design_power [sta::cmd_corner]]
if {[llength $power]!=24} {error "Unexpected OpenSTA power record"}
lassign $power internal switching leakage total
puts "PAGE_MACRO [lrange $power 16 19]"
puts "PAGE_CLOCK [lrange $power 12 15]"
puts "PAGE_POWER $assigned $missing $internal $switching $leakage $total"
