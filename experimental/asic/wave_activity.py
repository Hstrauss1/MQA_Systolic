"""Mapped gate replay for the H1,C2,N8,L4,W4 Q-streaming design."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile

from map_arrays import OUT, TOPS, ROOT
import activity_net
import replay_net
import gate_sram
from gate_sram_power import characterize,project
from check_wave_array import RTL,simulate,verify,build

NAME='score4'
STATIONARY=OUT.parent/'stationary'
TOPS[NAME]=('wave_array','','')
SOURCES=['baseline','reuse']


def save(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def capture(lib):
    results=[]
    stripe=int(NAME in ('stripe4','lean4'))
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        top=work/'top.sv'
        top.write_text('''module top;
            tb_wave_array #(.H(1),.N(8),.W(4),.L(4),.QSTREAM(1),.STRIPE(K_MODE),.LEAN(L_MODE)) t();
            initial begin
                $dumpfile("inputs.vcd");
                $dumpvars(0,t.dut.clk,t.dut.reset,t.dut.start_valid,t.dut.kv_valid,
                    t.dut.k_in,t.dut.v_in,t.dut.q_valid,t.dut.q_in,t.dut.out_ready);
            end
        endmodule
        '''.replace('K_MODE',str(stripe)).replace('L_MODE',str(int(NAME=='lean4'))))
        sim=build(work,lib,'top',RTL+[str(top)])
        for label in SOURCES:
            tensors,lines=simulate(work,sim,8,1,label,0)
            r=verify(tensors,lines,8,1,4,4,0,1,label,0,stripe=stripe)
            path=OUT/f'{NAME}_{label}.vcd'
            shutil.copyfile(work/'inputs.vcd',path)
            signals=list(replay_net.vcd(path))
            assert len(signals)-next(i for i,d in enumerate(signals) if d['kv_valid'])==r['cycles']
            print(label,r['cycles'],r['output_sha256'],flush=True)
            results.append({**r,NAME+'_cycles':r['cycles']})
    save(OUT/f'{NAME}_reference.csv',results)


def replay(portable,lib):
    activity_net.translate(NAME,portable)
    gate_sram.CASES=(NAME,)
    gate_sram.run(lib,NAME+'_gated')
    sim=replay_net.Simulator(NAME)
    activity=[]
    for r in read(OUT/f'{NAME}_reference.csv'):
        x=sim.replay(r['source'],r)
        assert x['ram_reads']==sum(int(r[k]) for k in ['k_reads','q_reads','v_reads','u_reads'])
        assert x['ram_writes']==8*32*3+int(r['u_writes'])
        print(x,flush=True)
        activity.append(x)
    save(STATIONARY/f'{NAME}_activity.csv',activity)
    banks=read(OUT/f'{NAME}_gated_banks.csv')
    meta=json.loads((OUT/f'{NAME}_map.json').read_text())
    gated=[project(r,[a for a in banks if a['source']==r['source']],meta,cell)
           for r in activity for cell in characterize()]
    save(STATIONARY/f'{NAME}_power.csv',gated)


def compare():
    rows=read(STATIONARY/f'{NAME}_power.csv')+read(OUT/'gated_power.csv')
    x={name:[r for r in rows if r['design']==name and float(r['slew_ps'])==30
             and float(r['incremental_wire_ff'])==0] for name in [NAME,'cached','paired2']}
    ctrl=read(STATIONARY/'wave_control.csv')
    benchmark={r['source']:r for r in ctrl if r['heads']=='1' and r['tokens']=='8' and r['stalls']=='0'}
    worst={}
    for name,tests in x.items():
        assert len(tests)==2 and {r['source'] for r in tests}==set(SOURCES)
        for row in tests:
            gold=benchmark[row['source']]
            assert row['sha256']==gold['serial_software_sha256' if name==NAME else 'output_sha256']
            assert float(gold['max_abs_vs_serial'])<1e-5
        worst[name]=max(tests,key=lambda r:float(r['total_w']))
    out=[]
    for name in ['cached','paired2']:
        a,b=worst[name],worst[NAME]
        rate=int(a['cycles'])/int(b['cycles'])
        area_a,area_b=[float(t['gated_area_um2']) for t in (a,b)]
        for mode in ['gated','original']:
            p,q=[float(t['total_w' if mode=='gated' else 'original_w']) for t in (a,b)]
            if mode=='gated':
                la,lb=[float(t['leakage_w']) for t in (a,b)]
                aa,ab=area_a,area_b
            else:
                la,lb=[float(read(path)[0]['leakage_w']) for path in
                       (OUT/(name+'_activity.csv'),STATIONARY/f'{NAME}_activity.csv')]
                aa,ab=[float(t['original_area_um2']) for t in (a,b)]
            cap=min(p,q)
            fa=(cap-la)/(p-la)
            fb=(cap-lb)/(q-lb)
            out.append(dict(reference=name,candidate=NAME,mode=mode,reference_clocks=a['cycles'],
                            clocks=b['cycles'],rate=rate,reference_area_um2=aa,area_um2=ab,
                            rate_per_area=rate*aa/ab,reference_mw=1000*p,candidate_mw=1000*q,
                            cap_mw=1000*cap,reference_mhz=fa*1000/6,candidate_mhz=fb*1000/6,
                            cap_rate=rate*fb/fa,energy_ratio=q/(p*rate),
                            reference_nj=6000*p*int(a['cycles'])/1000,
                            candidate_nj=6000*q*int(b['cycles'])/1000,
                            break_even_mw=(lb+rate*(cap-lb)/fa)*1000))
    save(STATIONARY/f'{NAME}_comparison.csv',out)
    for r in out:
        print(r)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['capture','replay','compare'])
    cli.add_argument('--windows-library',type=Path)
    cli.add_argument('--portable',type=Path)
    cli.add_argument('--stripe',action='store_true',help='use direct segmented K banks')
    cli.add_argument('--lean',action='store_true')
    args=cli.parse_args()
    if args.stripe or args.lean:
        NAME='lean4' if args.lean else 'stripe4'
        TOPS[NAME]=('wave_array','','')
    if args.action=='capture':
        capture(args.windows_library)
    elif args.action=='replay':
        replay(args.portable,args.windows_library)
        compare()
    else:
        compare()
