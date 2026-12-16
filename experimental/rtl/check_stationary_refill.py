"""Compare serial, in-place and overlapped pass boundaries with local feedback."""
import argparse
import csv
from pathlib import Path
import tempfile
import numpy as np

from check_carry_loop import PE, OUT, HERE, build, digest, pack, run, state, vectors

MODES = ('serial', 'overwrite', 'stagger')


def compile_top(work, lib, mode):
    tb = work/'controller.sv'
    tb.write_text(f'module top; tb_carry_loop #(.REFILL({mode})) test(); endmodule\n')
    return build(work, lib, 'top', ['sram_model.sv', *PE, 'linked_pe.v', 'payload_sram.v',
        'stationary_kv_sram.v', str(OUT.parent/'asic/banked_array.v'),
        'stationary_refill.v', 'carry_loop.v', 'tb_carry_loop.sv', str(tb)])


def check(work, sim, mode, label, n, stalls, gap, known):
    if label in ('baseline','reuse'):
        with np.load(OUT.parent/'activations/source'/(label+'.npz')) as f:
            q = f['q'][0,-n:]
            k, v = (f[name][-n:] for name in ('k','v'))
    else:
        q, k, v = vectors(n, 1, label)
    with (work/'linked.in').open('w') as f:
        print(n, stalls, file=f)
        for x in zip(k.reshape(-1,4), v.reshape(-1,4), q.reshape(-1,4)):
            print(*map(pack, x), file=f)
    cmd, env = sim
    data = run(work, ([*cmd, '+KV_GAP='+str(gap)], env), 'loop.out')
    returned, incoming, output = {}, {}, {}
    for row in data:
        if row[0] in ('I','R'):
            a = incoming if row[0]=='I' else returned
            key = tuple(map(int, row[1:3]))
            assert key not in a
            a[key] = digest(state(row[3:], 1, 4))
        elif row[0]=='F':
            assert int(row[1]) not in output
            output[int(row[1])] = state(row[2:], 1, 4)
    visits = [(b,i) for b in range(0,n,2) for i in range(b,n)]
    assert list(returned) == visits
    assert list(incoming) == [(b,i) for b,i in visits if b]
    assert list(output) == list(range(n))
    for b, i in visits:
        if b:
            assert incoming[b,i] == returned[b-2,i]
        if i < b+2:
            assert digest(output[i]) == returned[b,i]
        if (label,n,b,i) in known:
            assert known[label,n,b,i] == returned[b,i]
        elif mode==0 and not stalls and gap==1:
            known[label,n,b,i]=returned[b,i]
        else:
            raise AssertionError('Missing serial reference')
    assert data[-1][0]=='C'
    cycles, slots, states, qr, qw, ur, uw, mr, mw, peak_r, peak_w, *waits = map(int, data[-1][1:])
    passes = (n+1)//2
    drains = (1 + (n>1 and n%2)) if mode==2 else passes
    saved = len(incoming)
    assert states==len(visits) and slots==len(visits)+drains
    assert (qr,qw,ur,uw,mr,mw)==(32*saved,32*max(n-2,0),64*saved,64*saved,saved,saved)
    ideal = 115*slots + (32*n if mode==0 else 32*min(n,2)+passes-1)
    assert cycles>=ideal and (stalls or gap!=1 or cycles==ideal),(n,cycles,ideal)
    return dict(source=label, n=n, mode=MODES[mode], stall=stalls, kv_gap=gap,
                slots=slots, clocks=cycles, ideal=ideal, visits=states, restores=saved,
                kv_wait=waits[0], q_wait=waits[1], out_wait=waits[2],
                max_reads=peak_r, max_writes=peak_w, output_sha256=digest(np.stack(list(output.values()))))


def main(lib):
    known, rows = {}, []
    with (OUT/'prefixes.csv').open() as f:
        for r in csv.DictReader(f):
            known[r['source'],8,int(r['first_kv']),int(r['query'])]=r['state_sha256']
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for mode, name in enumerate(MODES):
            sim = compile_top(work,lib,mode)
            cases = [('baseline',8), ('reuse',8)] + [('late' if i==5 else 'random', i) for i in range(1,9)]
            for label,n in cases:
                for stalls,gap in [(0,1),(1,1)] + ([(0,g) for g in (2,3,4,6,8,12)] if label=='baseline' else []):
                    r=check(work,sim,mode,label,n,stalls,gap,known)
                    rows.append(r)
                    print(name,label,n,stalls,gap,r['clocks'],flush=True)
    with (OUT/'refill.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'matched transactions')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--windows-library',type=Path)
    main(cli.parse_args().windows_library)
