"""Reconcile buffered netlists and perturb RAM pin loading by 10 fF."""
from collections import Counter
import csv
import json
import math

from liberty_paths import attr, groups, library, read_top
from map_combined_sram import DIR, LIB, NAME, TOP, SERIAL, delay, save, validate, views


def audit(w,serial=False):
    stem=('serial' if serial else 'b')+str(w)
    with (DIR/f'{stem}_estimate.csv').open(newline='') as f:
        row=next(csv.DictReader(f))
    report=json.loads((DIR/f'{stem}_timing.json').read_text())
    name,top=read_top(DIR/f'{stem}_buffered.json')
    assert name==(SERIAL if serial else TOP)
    for p in ('q','k','v'):
        assert len(top['ports'][p]['bits'])==16*w
    macros={n:c for n,c in top['cells'].items() if c['type']==NAME}
    assert len(macros)==int(row['macro_count'])==(0 if serial else 2)+w//2
    counts=Counter(c['type'] for c in top['cells'].values() if c['type'] not in (NAME,'$scopeinfo'))
    assert sum(counts.values())==int(row['stdcells'])
    assert counts['DFF_X1']==int(row['registers'])==report['coverage']['reg_to_reg']
    assert counts==Counter(report['cell_counts_raw'])+Counter(c['buffer'] for c in report['buffers'])
    model,lef=views(False)
    params=validate(model,lef)
    areas={k:float(attr(b,'area','0')) for k,b in groups(LIB.read_text(encoding='utf8'),'cell')}
    total=sum(areas[k]*v for k,v in counts.items())+params['area_um2']*len(macros)
    assert math.isclose(total,float(row['area_um2']),abs_tol=1e-5)
    for key,record in report['paths'].items():
        assert math.isclose(record['delay_ns'],float(row[key]))
    assert report['coverage']['ram_to_output']==32
    assert report['coverage']['ram_to_reg']>0 and report['coverage']['reg_to_ram']>0
    # The underlying estimator attaches 5 fF to each primary output pin.
    # Repeated dummy pins price an extra 10 fF on every RAM read line. Only
    # RAM-to-register, not the synthetic output endpoints, is compared here.
    bits=[b for c in macros.values() for b in c['connections']['rd_out']]
    assert len(set(bits))==64*len(macros)
    top['ports']['probe_load']={'direction':'output','bits':bits*2}
    probe=delay(top,macros,library(LIB,set(counts)),params,model)
    assert probe['counters']['ram_slew_clamps']==0
    assert math.isclose(float(row['reg_to_reg']),probe['paths']['reg_to_reg']['delay_ns'])
    return dict(width=w,verified_macro_outputs=len(bits),ram_to_reg_ns=float(row['ram_to_reg']),
                plus10ff_ram_to_reg_ns=probe['paths']['ram_to_reg']['delay_ns'],
                nominal_max_ns=float(row['max_path_ns']),
                plus10ff_max_ns=max(r['delay_ns'] for r in probe['paths'].values()),
                stdcell_clips=probe['counters']['clipped_lookups'])


if __name__=='__main__':
    for serial in (False,True):
        rows=[audit(w,serial) for w in (4,8)]
        for row in rows:
            print(row,flush=True)
        save('serial_audit.csv' if serial else 'audit.csv',rows)
