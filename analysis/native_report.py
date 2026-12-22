"""Render the matched hardware tables from immutable CI summaries and RTL CSVs."""
from cluster_comparison import ROOT, OUT, PAIRS, read, collect, compare

NAMES={'linked':'Stationary, registers','cached':'Cached tile','banked':'Stationary, SRAM',
       'gated_direct':'Direct N8','gated_rolling':'Rolling N8','gated_cluster':'Cluster N8',
       'gated_dual':'Dual N8','gated_overlap':'Overlap N8','gated_fused':'Fused cluster N8',
       'gated_dual_fused':'Fused dual N8','gated_dual16':'Dual N16','gated_compact':'Wave N16',
       'gated_compact_swap':'Swapped wave N16','gated_compact_direct':'Direct wave N16',
       'gated_h4_dual':'Dual N16 H4','gated_h4_direct':'Direct N16 H4',
       'carry0':'Serial feedback','carry2':'Staggered feedback','paired2':'Paired cached tile',
       'score4':'Split L4, circulating K','stripe4':'Split L4, striped K',
       'lean4':'Striped, shared scalar','rolling2':'Rolling W4, two columns'}
NAMES.update({'core1050_'+k:NAMES[k]+' (1050 µm)' for k in ('cached','score4','stripe4','lean4')})
NAMES.update({'cg_'+k:NAMES[k]+' (DFF and RAM gates)' for k in ('lean4','cached','rolling2','paired2')})
NAMES['cg_rolling']='Rolling W4, four columns (DFF and RAM gates)'
NAMES.update(cg_paged_wave='Eight queries, paged wave',cg_paged_overlap='Eight queries, overlapped refill',
             cg_expanded_cache='Eight queries, expanded cache')


def gated_layouts(phys):
    """Use only completed layouts. Exclude vectorless dynamic estimates."""
    from dense_power import NAMES as cases, run
    required=['cg_'+d for d in cases]+['cg_paired2']
    missing=[NAMES[d] for d in required if d not in phys]
    if missing:
        return 'Awaiting complete extraction for ' + ', '.join(missing) + '.'
    ties={r['design']:int(r['mask_bit_ties'])+int(r['output_ties'])
          for r in read(OUT/'native_endpoints.csv')}
    failed=[NAMES[d] for d in required if
            min(float(phys[d][k]) for k in ('setup_ns','hold_ns'))<0 or
            str(ties[d])!=phys[d]['unconstrained']]
    if failed:
        return 'Timing or endpoint counts remain unresolved for ' + ', '.join(failed) + '.'
    from clocked_budget import load, MAIN, FULL
    records=load()[MAIN]
    area_cap=2*float(phys['cg_cached']['area_um2'])
    def rate(d):
        r=phys[d]
        a=records[d[3:]]
        return max([0.]+[c*min(FULL,FULL*(15/c-1000*float(r['leakage_w']))/float(a['dynamic_mw']))/
                         int(a['cycles']) for c in (1,2) if c*float(r['area_um2'])<=area_cap])
    best=max(required[1:],key=rate)
    if min(rate(best),rate('cg_lean4'))<=0:
        return 'The routed areas or leakage exceed the chosen comparison budget.'
    lines=[f"Substituting routed area and leakage into mapped activity yields **{rate('cg_lean4')/rate(best):.3f}×** "
           f"the best of the four routed controls on eight tokens ({NAMES[best]}). "
           f"The cell area budget is {area_cap:,.0f} µm², twice routed cached. "
           "The table uses the reuse input, 15 mW average, 1.1 V and a 166.67 MHz ceiling. "
           "Dynamic energy still comes from the pre-layout replay. This sensitivity excludes extracted clock "
           "and interconnect switching. The long-prompt model covers cached and the two rolling schedules.",
           '', '| Active window | Lean MHz | Fastest ideal control | Rate vs ideal | Rate vs finite single C2 |',
           '|---|---:|---|---:|---:|']
    for r in run(phys):
        if r['source']=='reuse' and r['profile'] in ('whole','page_dense','drain_late','page_late'):
            lines.append(f"| {r['profile']} | {r['lean4_mhz']:.2f} | {r['copies']} × {r['control']} | "
                         f"{r['rate_vs_perfect']:.3f}× | {r['rate_vs_finite']:.3f}× |")
    return '\n'.join(lines)


def table(method,records):
    result=['| Reference | Candidate | Clocks A / B | Power A / B (mW) | Cap (mW) | MHz A / B | Raw rate | Capped rate |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for a,b in PAIRS:
        if a not in records or b not in records:
            continue
        r=compare(records[a],records[b],method)
        result.append(f"| {NAMES[a]} | {NAMES[b]} | {r['reference_cycles']} / {r['candidate_cycles']} | "
                      f"{r['reference_mw']:.3f} / {r['candidate_mw']:.3f} | {r['cap_mw']:.3f} | "
                      f"{r['reference_mhz']:.2f} / {r['candidate_mhz']:.2f} | "
                      f"{r['uncapped_rate']:.4f}× | {r['capped_rate']:.4f}× |")
    return '\n'.join(result) if len(result)>2 else 'No complete matched pair in this snapshot.'


def physical_table(records):
    lines=['| Design | Stage | Area µm² | Router DRVs | Setup ns | Hold ns | Unconstrained | Total mW |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for name in NAMES:
        if name.startswith('gated_h4_'):
            continue
        r=records.get(name)
        if not r:
            lines.append(f'| {NAMES[name]} | No complete report | — | — | — | — | — | — |')
            continue
        lines.append(f"| [{NAMES[name]}]({r['job_url']}) | SPEF | {r['area_um2']} | "
                     f"{r['drvs']} | {r['setup_ns']} | {r['hold_ns']} | {r['unconstrained']} | "
                     f"{1000*float(r['total_w']):.3f} |")
    return '\n'.join(lines)


def energies(records):
    lines=['| Design | Gates | Mapped µm² | Reads | Writes | Window 1 mW | Window 2 mW |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name in NAMES:
        r=records.get(name)
        if not r or r['run']=='local':
            continue
        lines.append(f"| [{NAMES[name]}]({r['job_url']}) | {r['gates']} | {float(r['area_um2']):,.1f} | "
                     f"{int(r['reads']):,} | {int(r['writes']):,} | {float(r['baseline_w'])*1000:.3f} | "
                     f"{float(r['reuse_w'])*1000:.3f} |")
    return '\n'.join(lines)


def split_report(phys):
    lines=[]
    for design in ('score4','stripe4','lean4','core1050_score4','core1050_stripe4','core1050_lean4'):
        if design not in phys:
            lines.append(f'**{NAMES[design]}** has no complete extracted report in this snapshot.')
            continue
        r=phys[design]
        split=(f"**{NAMES[design]}** reached extraction at {r['area_um2']} µm². "
               f"Setup slack is {r['setup_ns']} ns and hold slack is {r['hold_ns']} ns.")
        wide=design.startswith('core1050_')
        a=phys.get('core1050_cached' if wide else 'cached')
        if not a or str(a['run'])!=('49894354966' if wide else '49886009719'):
            split+=' A complete cached result with the same hold margin is unavailable.'
        else:
            ratio=int(a['cycles'])/int(r['cycles'])*float(a['area_um2'])/float(r['area_um2'])
            split+=f" At a common clock its throughput per reported cell area is {ratio:.3f}× cached W4."
            if min(float(row[k]) for row in (a,r) for k in ('setup_ns','hold_ns'))<0:
                split+=' At least one design violates timing at 6 ns.'
        lines.append(split)
    return '\n\n'.join(lines)


def render():
    eg,phys=collect()
    eligible=[r for r in phys.values() if min(float(r[k]) for k in ('setup_ns','hold_ns'))>=0]
    files=list(sorted(OUT.glob('native_[0-9]*.csv')))+list(sorted(OUT.glob('energy_[0-9]*.csv')))
    links=' · '.join(f'[{f.stem}](../results/cluster/{f.name})' for f in files)
    feedback='The three feedback comparison jobs have no complete matched set in this snapshot.'
    if all(n in phys for n in ('carry0','carry2','paired2')):
        a,b=phys['paired2'],phys['carry2']
        pair=compare(a,b,'spef')
        feedback=(f"The staggered controller uses {pair['cycles_saved_pct']:.2f}% fewer clocks than the "
                  f"paired cached tile. Their reported areas are {b['area_um2']} and {a['area_um2']} µm² "
                  f"respectively. The ratio at the lower vectorless power is {pair['capped_rate']:.4f}×. "
                  f"Timing status on the modeled paths is **{pair['timing_at_6ns'].replace('_',' ')}**. "
                  "A workload-specific routed activity comparison remains open.")
    split=split_report(phys)
    return f"""# ASIC evidence for the matched tiles

> The query-stationary, clustered, striped and paged experiments are historical and **not the target architecture**.

[Research report](../CLUSTERED_ATTENTION.md) · [RTL results](compact.md) · [Numerical comparison](../results/cluster/matched_tiles.csv) · [Implementation workflow](../.github/workflows/attention-asic.yml)

{split}

The [interleaved MAC and VPU mesh](../INTERLEAVED_ATTENTION.md) uses four serial dot product contexts per column. Its summation order differs from the four-lane cached controls. Each has an independent numerical reference. The earlier feedback comparison below uses one head and shares arithmetic between dot products and value updates.

{feedback}

The one-head direct wave needs 3.05% fewer clocks than aligned dual broadcast on 16 tokens. At a shared **34.476 mW gate-replay cap** it instead delivers **1.93% less throughput**. The direct design draws 35.873 mW in its higher-power activation window. It would need to stay below 35.008 mW at the reference frequency to win under this cap and leakage model. Cutting bank writes helps the relay implementation, but leaves it behind the direct version.

With four heads the direct wave leads by **0.38%** under a shared **120.992 mW** gate-replay cap. At 166.67 MHz an extra 0.389 mW on direct alone would erase this lead. Each column now shares a KV read among four processing elements. Mapped areas differ by less than 0.02%. Neither four-head design has a routed timing or power result here.

## Method

Each comparison uses one copy of each design and a common capacity to fit the larger. One-head layouts use an 840 × 840 µm core unless marked 1050 µm, which denotes a 1050 × 1050 µm core. Die side length includes 20 µm of additional margin. Compare within each floorplan. The raw rate is candidate throughput divided by reference throughput at equal frequency. The capped rate assumes fixed leakage, voltage and dynamic energy per clock. With power $P$ measured or estimated at $f_0=1000/6$ MHz, leakage $L$, and common limit $B=\\min(P_A,P_B)$, the candidate runs at $f_0(B-L)/(P-L)$. Rate is frequency divided by clocks per tile. The comparison CSV also reports rate per unit cell area at the reference clock. Unused core area receives no fractional throughput credit.

A frequency cap is an operating assumption. Timing, memory service, switching and available slack can all change the ranking. Gate activity and routed vectorless power answer different questions. Neither supplies measured silicon power, thermal limits or spike behavior.

## Gate replay

Both public-code activation windows start at 2,040 for N8 and 2,032 for N16. The mapped ungated netlist is simulated to settled binary values on each rising edge. Its output digest must match the ordered RTL output. A separate simulation of the SRAM enable cones checks reads and writes and an Icarus test checks clock pulses and final readback. The power calculation adds latch-based clock gates, subtracts blocked memory clocks and applies Liberty at 1.1 V, 30 ps and no incremental wire load. It excludes glitch energy, extracted routing and global clock distribution. Each design uses the larger of its two window-average powers.

{energies(eg)}

All counts in this table include resident state as well as KV access. The [rolling and direct N8 inputs](../results/asic/gated_power.csv) predate the separate Linux replays. The H4 cases are synthesis and activity experiments only, with 80 banks and four times the Q and output interface widths. They use the native Ubuntu Yosys package for both designs. Compare within each pair, since the H1 cases use a pinned portable Yosys build. The H4 cells are outside the one-head physical floorplan.

{table('gated',eg)}

## Physical implementation

OpenROAD 2.0-17598-ga008522d8 targets the same [pinned Nangate45 platform](asic/platform.sha256) with synthetic 32 × 64 single-port memories and [6 ns constraints](asic/constraints.sdc). The [Tcl flow](asic/flow.tcl) builds the power grid, places cells and memories, synthesizes clocks, repairs setup and hold, routes and extracts parasitics. The public summaries require a routed flag, zero detailed-router violations and completed SPEF extraction before admitting a power row. The vectorless comparison assumes 10% activity and 50% duty on inputs with reset inactive. Clock gates receive propagated activity, not workload-specific CE traces.

This snapshot contains **{len(phys)} complete extracted implementations** out of {sum(not n.startswith('gated_h4_') for n in NAMES)} one-head cases. **{len(eligible)}** report nonnegative setup and hold slack on timed paths. The unconstrained column is the count at initial setup checking. Constant mask inputs and unused upper result-index bits need separate accounting. A nonnegative slack does not by itself establish coverage of all paths. Router checks do not certify antenna, density, power integrity, fabrication-rule compliance or multicorner signoff.

{physical_table(phys)}

### Clock-gated layouts at 15 mW

The [full-page comparison](../PAGE_RESULTS.md) uses pin-by-pin post-route workload activity. The earlier eight-token sensitivity below uses mapped switching and extracted leakage.

The [five additional routes](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49948576509) include actual replicated register gates and one clock gate per SRAM. Each [physical input](asic/clocked_physical.py) is checked by reimporting the structural netlist. The [15 mW study](../STRIPED_ATTENTION.md) defines the activity profiles and their limitations.

{gated_layouts(phys)}

The [endpoint audit](../results/cluster/native_endpoints.csv) reconciles the number of constant ties with the initial warning count for each available implementation. The cached tile's 1,419 warnings match 1,408 high mask bits and 11 zero upper index bits. The audit inspects the mapped connectivity directly, including clock sources and one consumer per tied mask bit. Count agreement is supporting evidence. A timing tool's per-endpoint path listing is still needed for full coverage.

### Matched routed power estimates

{table('spef',phys)}

The inferred 25.953 mW for rolling and 532.155 mW for direct N8 differ by more than 20×, despite similar gate replay estimates. Exclude this vectorless ranking from performance conclusions until workload activity and clock propagation are reconciled.

Treat a capped rate as a sensitivity estimate wherever either setup or hold slack is negative or endpoint coverage is unresolved. Reducing frequency cannot repair a hold failure. Area is the OpenROAD design-area report after repair. Earlier mapped areas count standard cells and macros before physical buffering.

## Audit trail

The [lower-density implementation](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49894354966) retains the mapped netlists and constraints with a 1050 µm core and 0.39 target placement density. This increases the footprint by 56.25%. The 840 µm circulating array stopped at global routing with congestion after hold repair. The larger run extracted all three original designs despite the aggregate workflow failure. The [shared scalar and rolling control batch](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49946288280) uses the same libraries and 6 ns clock. All these physical netlists have ungated clocks. Workload estimates with clock gating remain separate.

Two striped 840 µm jobs completed extraction, then the first version of the report parser required an incorrect Verilog module name. Both summaries are recoverable from the original logs using the corrected parser. The result collector verifies the run revisions, routed status, zero violations, area, slack, endpoint count and power components. Original GitHub failure labels remain in the CSV.


The [circulating array and cached control](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719) and [striped array](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49888354889) use a 6 ns period and 150 ps hold repair margin. All three physical inputs use ungated memories. The matched area comparison above requires a completed cached route from the circulating array run. The physical table retains earlier completed results when a new attempt fails.

The first [circulating attempt](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49886009719/job/153734205591) stopped after clock synthesis. The tool found 15,039 endpoints requiring hold repair and inserted 31,418 buffers before reaching RSZ-0060. Its −0.3573 ns pre-repair hold slack and 356,405 µm² placement estimate are intermediate values. The [second pass for both split arrays](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49889536474) raises the [resizer buffer limit](https://github.com/The-OpenROAD-Project/OpenROAD/blob/a008522d8/src/rsz/src/Resizer.tcl#L557-L562) from 20% to 45%. Timing targets, core dimensions, libraries and netlists are unchanged. Cached W4 retains the original limit. All inserted cells count toward reported area.

The [feedback comparison](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49872836831) requests a 150 ps hold repair margin for all three cases. Its original summary script omitted those case names. For this batch only, the [recovery script](asic/finish_runs.py) can read the archived OpenROAD text logs. The job conclusion retains the original reporting failure. Admission still requires the physical completion checks above.

The [first native run](https://github.com/Hstrauss1/MQA_Systolic/actions/runs/49857347180) reached clock-tree synthesis. OpenSTA's handling of unused unknown-valued aliases created a ground net that TritonRoute refused at pin access. The [physical input check](asic/physical_netlist.py) deletes only alias assignments with proven absence of readers, preserving the original functional map for power replay. The corrected flow also reserves 45 ps of hold margin and 80 ps of setup margin. Earlier [local emulator logs](../results/asic/physical-status.md) are historical. Two local jobs timed out and the remaining obsolete local runs were retired.

Some runner attempts stopped before physical work because an Ubuntu mirror was updating. The swap design also required checking two unused vector bits separately. Failed attempts remain in the evidence. A failed physical attempt can still have a verified, separate activity result. The comparison takes the latest complete physical result per design and checks that repeated activity results agree on hashes and measurements.

{links}

## Reproduction

Run the [workflow](../.github/workflows/attention-asic.yml) on a research branch with selected design names in [native-batch.json](asic/native-batch.json). The [case list](asic/native_inputs.py) contains every supported design. The five earlier mapped tops are supplied as compressed, hash-checked structural Verilog. Other jobs map the RTL and verify the checked-in traces. Temporary Actions artifacts retain logs and physical outputs for 30 days. The CSVs above preserve stage, timing, power, job links and artifact identifiers. To regenerate the tables from those CSVs run

~~~powershell
python -B analysis/cluster_comparison.py
python -B analysis/native_report.py
~~~

To refresh a run from public metadata use the numeric run identifiers from the evidence filenames as arguments to [native_fetch.py](asic/native_fetch.py). The public subset lacks full path reports. Review the archived logs or rerun the workflow before treating timing as closed.
"""


if __name__=='__main__':
    (ROOT/'experimental/native-results.md').write_text(render(),encoding='utf-8',newline='\n')
