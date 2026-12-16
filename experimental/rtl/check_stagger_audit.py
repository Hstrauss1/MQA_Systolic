"""Join checked control/PE runs, previous baselines and the separate DMA model."""
import csv
import sys
from check_stagger import OUT, order, save

sys.path.insert(0,str(OUT.parents[1]/'analysis'))
import gap_wave


def rows(name):
    with (OUT/name).open() as src:
        return list(csv.DictReader(src))


def audit():
    combined = []
    for w in (4,8):
        measured = rows(f'stagger_w{w}.csv')
        for c in (4,8):
            # Reuse the already simulated C4 record only if its full payload
            # matches on the identical fixture and arithmetic width.
            if c==4:
                baseline = {row['relay']:row for row in rows('paired.csv')
                            if row['design']==f'b{w}' and row['case']=='random' and row['stalls']=='0'}
                pair = baseline['sram']
            else:
                baseline = {row['mode']:row for row in measured
                            if int(row['positions'])==c and row['stalls']=='0'}
                pair = baseline['pair']
            rolling = baseline['rolling']
            for row in measured:
                if int(row['positions'])!=c or row['mode']!='stagger':
                    continue
                assert row['state_sha256']==pair['state_sha256']==rolling['state_sha256']
                if row['stalls']!='0':
                    continue
                ii = int(row['interval'])
                k = int(row['swap'])
                n = int(row['cycles'])
                assert int(row['key_steps'])-int(pair['key_steps'])==k
                hidden = int(row['second_tile_overlapped_beats'])
                assert n==int(pair['cycles'])+k*ii-hidden
                combined.append(dict(lanes=w,positions=c,tokens=2*c,swap=k,
                    four_row_dma_compatible=int(k%4==0),rolling=int(rolling['cycles']),
                    paired=int(pair['cycles']),staggered=n,extra_compute=k*ii,hidden_output=hidden,
                    saved_vs_pair=int(pair['cycles'])-n,saved_vs_rolling=int(rolling['cycles'])-n))
    assert len(combined)==6
    save(OUT/'stagger_summary.csv',combined)
    dma = []
    for r in rows('stagger_drain.csv'):
        c,k,ii = int(r['positions']),int(r['swap']),int(r['interval'])
        if k%4:
            continue
        w = {115:4,71:8}[ii]
        bursts = []
        for j in range(0,c,4):
            count = min(4,c-j)
            offset = gap_wave.exchange(j,c,k)
            bursts.append((j-offset,c-offset-count,list(range(j,j+count))))
        assert [(t,j) for t,start,batch in sorted(bursts) for j in batch]==order(c,k)
        normal = gap_wave.window(w,c,-1,c%8,0,reverse_o=True)
        skew = gap_wave.staggered(w,c,c%8,k)
        dma.append(dict(**r,model_output_offset=c%8,model_normal=normal,
                        model_staggered=skew,model_saved=normal-skew))
    save(OUT/'stagger_dma.csv',dma)
    print(f'PASS {len(combined)} matched arithmetic cases and {len(dma)} controller/DMA permutations')


if __name__=='__main__':
    audit()
