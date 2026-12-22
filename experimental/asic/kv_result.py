"""Fail closed on route or clock evidence. Export scalars as public CI annotations."""
import json
from pathlib import Path
import re
import sys
from equal_power import TOTAL, SLACK

BASE=Path('results/asic')


def collect(top):
    log=(BASE/f'{top}-native.log').read_text(errors='replace')
    assert f'ASIC_START {top} {top} 1440 power' in log
    assert 'ASIC_ROUTE 1 DRVS 0' in log and f'ASIC_DONE {top} power' in log
    log=log.split('ASIC_EXTRACTED_TIMING')[-1]
    logic=re.findall(r'Design area ([\d.]+) u\^2',log)
    slacks=[float(m[1]) for line in log.splitlines() if (m:=SLACK.match(line.strip()))]
    assert len(slacks)>=2 and logic,(slacks,logic)
    meta=json.loads((BASE/f'{top}-map.json').read_text())
    cycles=int((BASE/f'{top}-activity'/'cycles.txt').read_text())
    record=dict(top=top,period_ns=12,area_um2=float(logic[-1]),sram_banks=meta['sram_banks'],
                cycles=cycles,setup_ns=slacks[0],hold_ns=slacks[1],drvs=0)
    for act in ('0.05','0.10','0.20'):
        section=log.split('ASIC_POWER vectorless '+act)[1]
        power=next(m.groups() for line in section.splitlines() if (m:=TOTAL.match(line.strip())))
        record[act]=list(map(float,power))
    annotated=(BASE/f'{top}-ports.log').read_text(errors='replace')
    result=next(line.split() for line in annotated.splitlines() if line.startswith('PAGE_POWER '))
    assert result[1:3]==['388','0'],result
    record['ports']=list(map(float,result[3:]))
    for key in ('ports','0.05','0.10','0.20'):
        power=record[key]
        assert len(power)==4 and 0<power[2]<power[3] and abs(sum(power[:3])/power[3]-1)<.001
    return record


if __name__=='__main__':
    top=sys.argv[1]
    row=collect(top)
    (BASE/f'{top}-route.json').write_text(json.dumps(row,indent=2)+'\n')
    print('::notice title=KV extracted::'+json.dumps(row,separators=(',',':')))
    if min(row['setup_ns'],row['hold_ns'])<0:
        print('::warning title=Timing::Negative slack, exclude this point from operating claims')
