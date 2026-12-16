"""Switching and leakage of a register-buffered column with changing queries."""
import argparse
import csv
import numpy as np

from map_linked import OUT
from power_pe import GatePE, estimate, read_power_lib, wide


def exercise_link(pe, samples=12, seed=312, mask=False):
    # One stationary K,V. Each query arrives with the state for 16 previous
    # keys, quantized from FP64. Warm up one slot and measure steady traffic.
    rng = np.random.default_rng(seed)
    k,v=rng.normal(size=(2,17,128)).astype('<f2')
    q=rng.normal(size=(samples+1,128)).astype('<f2')
    logits=q.astype('f8')@k.astype('f8').T/np.sqrt(128)
    def states(end):
        scores=logits[:,:end]
        top=scores.max(axis=1)
        weights=np.exp(scores-top[:,None])
        return np.column_stack((top,weights.sum(axis=1),weights@v[:end].astype('f8')))
    prior=states(16).astype('<f4')
    expected=prior if mask else states(17)
    words=prior.view('<u4')
    width=pe.qw
    beats=128//width
    ii=15+beats+width-1+2*beats+1
    for _ in range(3):
        pe.tick(False, reset=1, u_ready=1, done_ready=1)
    max_error=0.
    for slot in range(samples+1):
        outputs=[]
        for t in range(ii):
            signals=dict(reset=0,start_valid=t==0,qk_valid=1<=t<=beats,uv_valid=1,
                         m_in=words[slot,0],l_in=words[slot,1],live_in=1,
                         remaining_in=0 if mask else 1)
            if signals['qk_valid']:
                i=width*(t-1)
                signals['q_in']=wide(q[slot].view('u2'),i,width,16)
                signals['k']=wide(k[-1].view('u2'),i,width,16)
            output=t-(ii-2*beats)
            consume=output+3
            take_uv=0<=consume<2*beats and consume%2==0
            if take_uv:
                signals['v']=wide(v[-1].view('u2'),width*(consume//2),width,16)
            send_u=0<=output<2*beats and output%2==0
            if send_u:
                signals['u_in']=wide(words[slot,2:],width*(output//2),width,32)
            row=pe.tick(slot!=0, **signals)
            assert row['start_ready']==(t==0) and row['qk_ready']==signals['qk_valid']
            assert row['uv_ready']==take_uv and row['u_valid']==send_u
            assert row['done_valid']==(t==ii-1)
            if send_u:
                outputs.extend((row['u_out']>>(j*32))&0xffffffff for j in range(width))
        assert len(outputs)==128
        if slot:
            assert row['live_out'] and row['remaining_out']==0
            actual=np.array([row['m_out'],row['l_out'],*outputs],dtype='<u4').view('<f4')
            if mask:
                np.testing.assert_array_equal(actual.view('<u4'),words[slot-1])
            else:
                np.testing.assert_allclose(actual,expected[slot-1],rtol=2e-5,atol=3e-5)
            max_error=max(max_error,float(np.abs(actual-expected[slot-1]).max()))
    assert pe.cycles==samples*ii
    return max_error


def main(args):
    voltage,lib=read_power_lib()
    for name in args.design:
        rows=[]
        for mask in (False,True):
            pe=GatePE(OUT/f'{name}_buffered.json',lib)
            error=exercise_link(pe,args.samples,args.seed,mask)
            estimate(name,rows,pe,args.samples,voltage,5.,error)
            rows[-1].update(mask=int(mask),seed=args.seed)
            print(name,'masked',mask,'subtotal (pJ)',rows[-1]['subtotal_pj_per_key'],
                  'max error',error,flush=True)
        assert rows[0]['clock_pin_pj']==rows[1]['clock_pin_pj']
        assert rows[0]['leakage_pj']==rows[1]['leakage_pj']
        with (OUT/f'{name}_power.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--design',nargs='+',default=['link4','link8'],
                     choices=['link4','link8','quiet4'])
    cli.add_argument('--samples',type=int,default=12)
    cli.add_argument('--seed',type=int,default=312)
    args=cli.parse_args()
    if args.samples<1:
        cli.error('expected a positive sample count')
    main(args)
