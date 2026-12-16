"""Replay the original two-column SRAM tile and audit every re-injected prefix."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_arrays import OUT, RTL, PE, build, execute, state
from check_long_accuracy import software


def build_banked(work, lib):
    # This DUT has two physical K/V columns. The testbench, not the DUT,
    # holds full per-query state across passes and supplies the Q stream.
    src = (RTL/'tb_linked_array.sv').read_text()
    old = 'linked_array #(.W(W),.H(H),.C(C),'
    assert src.count(old) == 1
    src = src.replace(old, 'banked_array #(.W(W),.H(H),.C(C),.SRAM(1),')
    src += '\nmodule tb_trace; tb_linked_array #(.W(4),.H(1),.C(2)) t(); endmodule\n'
    bench = work/'trace.sv'
    bench.write_text(src)
    return build(work, lib, 'tb_trace', ['sram_model.sv', *PE, 'linked_pe.v',
        'payload_sram.v', 'stationary_kv_sram.v', str(OUT/'banked_array.v'), str(bench)])


def prefix(q, k, v):
    scores = k.astype('f8') @ q.astype('f8') / np.sqrt(128.)
    m = scores.max()
    weights = np.exp(scores - m)
    return np.r_[m, weights.sum(), weights @ v.astype('f8')]


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def trace(work, label, q, k, v, actual, cycles, gold):
    assert digest(actual) == gold['output_sha256']
    assert cycles == int(gold['linked_cycles'])
    words = iter(r.split() for r in (work/'linked.out').read_text().splitlines())
    records, times, prior = [], [], {}
    for base in range(0, 8, 2):
        for i in range(base, 8):
            r = next(words)
            assert r[:3] == ['R', str(base), str(i)]
            received = state(r[3:], 1, 4)[0]
            end = min(i + 1, base + 2)
            ref = prefix(q[i], k[:end], v[:end])
            exact = software(q[i], k[:end], v[:end], 4)[0][-1, 1:]
            np.testing.assert_array_equal(received.view('u4'), exact.view('u4'))
            np.testing.assert_allclose(received, ref, rtol=2e-5, atol=3e-5)
            normalized = received[2:].astype('f8')/received[1]
            err = np.max(np.abs(normalized - ref[2:]/ref[1]))
            finishing = end == i + 1
            if finishing:
                np.testing.assert_array_equal(received.view('u4'), actual[i, 0].view('u4'))
            assert (i in prior) == (base > 0)
            records.append(dict(source=label, pass_id=base//2+1, query=i, first_kv=base,
                last_kv=end-1, action='finish' if finishing else 'save',
                m=float(received[0]), denominator=float(received[1]), u0=float(received[2]),
                normalized0=float(normalized[0]), max_abs_error=err,
                prior_sha256=prior.pop(i, ''), state_sha256=digest(received)))
            if not finishing:
                prior[i] = digest(received)
        tag, idx, load, comp = next(words)
        assert tag == 'T' and int(idx) == base and int(load) == 64
        assert int(comp) == (9-base)*115 and sorted(prior) == list(range(base+2, 8))
        times.append(dict(source=label, pass_id=base//2+1, col0=base, col1=base+1,
            queries=8-base, restored=8-base if base else 0, finished=2, saved=len(prior),
            live_state_bytes=520*len(prior), load_cycles=int(load), compute_cycles=int(comp),
            cycles=int(load)+int(comp)))
    assert next(words, None) is None and sum(t['cycles'] for t in times) == cycles
    return records, times


def run(lib):
    with (OUT/'rtl.csv').open() as f:
        gold = {r['source']:r for r in csv.DictReader(f) if r['tokens']=='8'}
    assert set(gold)=={'baseline','reuse'}
    rows, times, ports = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cmd, env = build_banked(work, lib)
        for label, g in gold.items():
            with np.load(OUT.parent/'activations/source'/(label+'.npz')) as inp:
                q = inp['q'][0,2040:2048]
                k, v = (inp[a][2040:2048] for a in ('k', 'v'))
            # execute() uses the linked streaming protocol for either KV store.
            a, cycles, err = execute('linked', work, cmd, env, q, k, v)
            rr, tt = trace(work, label, q, k, v, a, cycles, g)
            rows.extend(rr)
            times.extend(tt)
            original = (work/'linked.out').read_text().splitlines()
            expected = [line for line in original if line.startswith('R ')]
            for p in (8, 7, 6, 5, 4, 3, 2, 1):
                res = subprocess.run([*cmd, f'+PORT={p}'], cwd=work, env=env, timeout=90,
                                     check=True, capture_output=True, text=True)
                assert 'PASS' in res.stdout
                lines = (work/'linked.out').read_text().splitlines()
                assert [line for line in lines if line.startswith('R ')] == expected
                spans = [list(map(int, s.split()[2:])) for s in lines if s.startswith('T ')]
                assert len(spans) == 4
                duration = sum(sum(r) for r in spans)
                ports.append(dict(source=label, bytes_per_clock_per_direction=2*p,
                    cycles=duration, delta_vs_cached_cycles=duration-int(g['cached_cycles']),
                    final_sha256=digest(a)))
            print(label, 'FP32 state records', len(rr), 'clocks', cycles, 'max final error', err)
    dest = OUT.parent/'stationary'
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [('prefixes', rows), ('passes', times), ('ports', ports)]:
        with (dest/(name+'.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library', type=Path)
    run(parser.parse_args().windows_library)
