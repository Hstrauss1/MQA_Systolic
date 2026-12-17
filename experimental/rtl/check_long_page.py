"""Replay the final query group of a 128-key context to sample sustained activity."""
import argparse
import csv
from pathlib import Path
import tempfile

import check_expanded_cache as cache
from check_paged_wave import RTL, ASIC, OUT, verify, save
from page_vectors import prepare, simulate


def run(top, lib):
    expanded = top == 'expanded_cache'
    overlap = top == 'paged_overlap'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sim = cache.prepare(work, lib) if expanded else prepare(
            work, lib, top, RTL + (['paged_overlap.v'] if overlap else []))
        args = simulate(work, sim, 'reuse', 16, 0, ASIC/f'{top}_sustained.vcd')
        check = (work, *args, 'reuse', 16, 0)
        row = cache.verify(*check) if expanded else verify(*check, overlap)
    with (OUT/f'{top}.csv').open() as f:
        reference, = [r for r in csv.DictReader(f) if
                      (r['source'], r['pages'], r['stalls']) == ('reuse', '16', '0')]
    for key in ('cycles', 'input_sha256', 'output_sha256', 'ram_reads', 'ram_writes', 'kv_starts'):
        assert reference[key] == str(row[key]), (top, key)
    save(ASIC/f'{top}_sustained_reference.csv', [row])
    print('PASS', top, row['cycles'], row['output_sha256'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--windows-library', type=Path)
    options = p.parse_args()
    for top in ('paged_overlap', 'paged_wave', 'expanded_cache'):
        run(top, options.windows_library)
