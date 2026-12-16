"""Verify the Icarus RTL state after every block and all row outputs."""
import argparse
import csv
import math

from block_sim import EDGES, LONG, CONFIGS, OUT, digest, fixture_hash, path, stream
from check_long_accuracy import ATOL, RTOL, block_merge, dense, fixed_exp, software
import numpy as np


def reference(q,k,v,w,b):
    # Re-run the original PE model independently on every real block.
    # This path uses no padding. It also checks the previous vectorized
    # proposal to distinguish algorithm and RTL implementation changes.
    states=[]
    for i in range(0,len(k),b):
        new=software(q,k[i:i+b],v[i:i+b],w)[0][-1,1:].copy()
        if states:
            old=states[-1]
            high,low=(new,old) if new[0]>old[0] else (old,new)
            factor=fixed_exp(np.array([low[0]-high[0]],dtype='f4'))[0]
            new[0]=high[0]
            new[1:]=high[1:] + low[1:] * factor
        states.append(new)
    return np.stack(states)


def audit(mode,name,n,stalls,rows,abort):
    w,b=CONFIGS[mode]
    q,k,v=stream(name,n)
    ends=np.minimum(np.arange(0,n,b)+b,n)
    blocks=len(ends)
    with np.load(path(mode,name,n),allow_pickle=False) as src:
        if str(src['rtl'])!=digest() or str(src['fixture'])!=fixture_hash(q,k,v,stalls):
            raise ValueError('Stale simulation fixture or RTL')
        words=src['data'].reshape(rows,blocks+1,130)
        ticks=src['ticks'].reshape(rows,blocks+2)
    # Last entry per row was collected through the output port. The earlier
    # entries are testbench taps after each completed merge.
    expected=reference(q,k,v,w,b).view('u4')
    for row in range(rows):
        np.testing.assert_array_equal(words[row,:-1],expected,
                                      err_msg=f'{mode} {name} {n} block state mismatch')
        np.testing.assert_array_equal(words[row,-1],expected[-1])
    ii={4:115,8:71}[w]
    expected_ticks=ends*ii+131+139*np.arange(blocks)
    no_stalls=np.r_[expected_ticks,expected_ticks[-1],expected_ticks[-1]+128]
    if stalls:
        if np.any(ticks<no_stalls) or np.any(ticks[:,-1]<=no_stalls[-1]):
            raise AssertionError('unexpected stall timing')
    else:
        np.testing.assert_array_equal(ticks,np.tile(no_stalls,(rows,1)))
    observed=words[0,:-1].view('f4').astype('f8')
    output=observed[:,2:] / observed[:,1:2]
    if not np.isfinite(output).all() or np.min(observed[:,1])<1:
        raise ValueError('Invalid normalization')
    unblocked=software(q,k,v,w)[0]
    baseline=unblocked[ends-1,3:].astype('f8')/unblocked[ends-1,2:3].astype('f8')
    np.testing.assert_array_equal(output[-1],block_merge(unblocked[:,0],v,b))
    scores=k.astype('f8') @ q.astype('f8') / math.sqrt(128)
    golden=dense(scores,v,prefixes=True)[ends-1]
    tol=ATOL+RTOL*np.abs(golden)
    errors=np.abs(output-golden)
    serial_errors=np.abs(baseline-golden)
    common=dict(mode=mode,lanes=w,block=b,fixture=name,keys=n)
    checkpoints=[dict(**common,end=int(end),elapsed_cycles=int(ticks[0,i]),
                      serial_model_max_abs=serial_errors[i].max(),rtl_max_abs=errors[i].max(),
                      rtl_failed_lanes=int(np.sum(errors[i]>tol[i])))
                 for i,end in enumerate(ends)]
    summary=dict(**common,rows=rows,blocks=blocks,stalls=stalls,reset_mid_merge=abort,
                 raw_block_words=blocks*rows*130,output_words=rows*130,
                 word_mismatches=0,pe_cycles=n*ii,merge_cycles=131+(blocks-1)*139,
                 no_stall_cycles_with_drain=int(no_stalls[-1]),
                 measured_first_row_cycles=int(ticks[0,-1]),cycles_all_rows=int(ticks[:,-1].sum()),
                 serial_model_final_max_abs=serial_errors[-1].max(),
                 serial_model_failed_lanes=int(np.sum(serial_errors[-1]>tol[-1])),
                 rtl_final_max_abs=errors[-1].max(),rtl_failed_lanes=int(np.sum(errors[-1]>tol[-1])),
                 worst_block_max_abs=errors.max(),
                 failed_boundaries=int(np.sum(np.any(errors>tol,axis=1))),
                 reference_first_component=golden[-1,0],rtl_first_component=output[-1,0])
    print(mode,name,n,'exact',summary['raw_block_words'],'words',
          'max %.6g -> %.6g'%(serial_errors[-1].max(),errors[-1].max()),
          'failed',summary['rtl_failed_lanes'],'boundaries',summary['failed_boundaries'])
    return summary,checkpoints


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available',action='store_true',help='Audit available fixtures only')
    args=parser.parse_args()
    summary=[]
    details=[]
    for mode in CONFIGS:
        for case in EDGES+(LONG if mode[0]=='c' else []):
            if args.available and not path(mode,*case[:2]).exists():
                continue
            item,points=audit(mode,*case)
            summary.append(item)
            details.extend(points)
    if not summary:
        raise RuntimeError('Run block_sim.py first')
    for name,table in [('summary',summary),('boundaries',details)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    for key in ('rows','raw_block_words','output_words'):
        print(key,sum(item[key] for item in summary))
    print('keys',sum(item['keys']*item['rows'] for item in summary))
