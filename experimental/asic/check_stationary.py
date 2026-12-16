"""Test K,V macro prefetch against the exact same linked recurrence and stall patterns."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile
from banked import ROOT, generate

sys.path.insert(0,str(ROOT/'experimental/rtl'))
from check_cached import build, PE
from check_linked import CONFIGS, exercise


def main(lib):
    array=generate()
    original=(ROOT/'experimental/rtl/tb_linked_array.sv').read_text()
    source=original.replace('linked_array #(.W(W),.H(H),.C(C),','banked_array #(.W(W),.H(H),.C(C),.SRAM(1),')
    # Keep implicit reset, priming and each backpressure check unchanged.
    assert source!=original
    rows=[]
    for w,h,c in [(4,1,2),(4,2,3),(8,2,3)]:
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            bench=work/'tb.sv'
            bench.write_text(source+f'\nmodule tb; tb_linked_array #(.W({w}),.H({h}),.C({c})) t(); endmodule\n')
            cmd,env=build(work,lib,'tb',['sram_model.sv',*PE,'linked_pe.v','payload_sram.v',
                         'stationary_kv_sram.v',str(array),str(bench)])
            CONFIGS['banked']=(w,h,c)
            for n,case in ((1,'tie'),(c,'random'),(2*c+1,'late'),(8,'random')):
                first=None
                for stall,port in ((0,2*w),(1,2*w),(1,1)):
                    payload,r=exercise(work,[*cmd,f'+PORT={port}'],env,'banked',n,stall,case,port)
                    assert first is None or first==payload
                    first=payload
                    rows.append(dict(**r,port=port))
    with (ROOT/'results/asic/banked_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'banked timing and accuracy checks passed, max error',max(r['max_abs_normalized'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--windows-library',type=Path)
    main(p.parse_args().windows_library)
