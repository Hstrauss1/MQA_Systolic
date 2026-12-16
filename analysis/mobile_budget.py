"""Count MACs and bytes for illustrative on-device requests. No phone timings."""
from dataclasses import dataclass
from pathlib import Path
import csv


@dataclass(frozen=True)
class Decoder:
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv: int
    vocab: int = 151936

    @property
    def kv_dim(self):
        assert self.hidden % self.heads == 0
        return self.kv * (self.hidden // self.heads)

    @property
    def core(self):
        d=self.hidden
        return self.layers*(2*d*d + 2*d*self.kv_dim + 3*d*self.intermediate)

    @property
    def readout(self):
        return self.hidden*self.vocab

    def macs(self,n,prefix=0):
        # Produce the first token. Query/KV projections only on the new suffix.
        assert n>prefix>=0
        pairs=(n*(n+1)-prefix*(prefix+1))//2
        attn=2*self.hidden*self.layers*pairs
        return (n-prefix)*self.core+self.readout+attn,attn


MODELS={'Qwen2.5-0.5B-Instruct':Decoder(24,896,4864,14,2),
        'Qwen2.5-1.5B-Instruct':Decoder(28,1536,8960,12,2)}
# Prompt length, output length, candidate reused prefix. Synthetic scenarios.
TASKS={'device_command':(64,12,48),'reply':(256,16,192),
       'notification_digest':(512,32,384),'thread_actions':(2048,48,1536),
       'document_question':(4096,64,3072)}


def budget(model,task,kv_bits):
    d=MODELS[model]
    n,m,p=TASKS[task]
    # 4-bit weights + one FP16 scale per 64 weights. One copy of tied embedding.
    assert (d.core+d.readout)%64==0
    weights=(d.core+d.readout)*34//64
    kv_per=2*d.kv_dim*d.layers*kv_bits//8
    total,attn=d.macs(n)
    warm,remaining=d.macs(n,p)
    # Full weight scan plus one read per KV pair (ideal GQA sharing) for
    # every generated token after the first. Excludes traffic for prefill.
    steps=m-1
    decode=steps*weights+kv_per*(steps*n+steps*(steps-1)//2)
    assert 0<remaining<attn<total and warm<total
    return dict(model=model,scenario=task,input_tokens=n,output_tokens=m,prefix_tokens=p,
        weight_matrices_mb=weights/1e6,kv_bits=kv_bits,kv_kib_per_token=kv_per/1024,
        kv_mib=n*kv_per/2**20,prefix_mib=p*kv_per/2**20,
        cold_gmac=total/1e9,cold_attention_gmac=attn/1e9,warm_gmac=warm/1e9,
        warm_saved_pct=100*(total-warm)/total,attention_mac_pct=100*attn/total,
        time_saved_pct_if_2pct_faster_attention_only=100*(attn/total)*0.02,
        decode_after_first_gb=decode/1e9,read_gbps_at_30_tps=30*(weights+kv_per*n)/1e9)


def mobile_schedules(model,task):
    """Aligned prompt and suffix. Broadcast blocks are contiguous and full."""
    d=MODELS[model]
    n,_,p=TASKS[task]
    for prefix in (0,p):
        suffix=n-prefix
        pairs=suffix*(n+prefix+1)//2
        for c in (2,4,8,16):
            if suffix%(2*c):
                continue
            # A cached prefix lengthens every row by the same amount.
            # Each pair of full tiles assigns two rows to each column.
            wave=pairs//c
            ends=list(range(prefix+c//2,n+1,c//2))
            # The broadcast endpoints occur in sets of four. Assign outer
            # endpoints to A and the middle two to B. Equal totals attain
            # the half-work bound for any ordering of these full blocks.
            a=sum(ends[::4])+sum(ends[3::4])
            b=sum(ends[1::4])+sum(ends[2::4])
            assert wave*c==pairs and a==b and a-wave==suffix//4-suffix//(2*c)
            total,attn=d.macs(n,prefix)
            gain=1-wave/a
            yield dict(model=model,scenario=task,prompt=n,cached=prefix,new_tokens=suffix,
                       columns=c,query_heads_per_kv=d.heads//d.kv,
                       wave_slots=wave,dual_slots=a,slot_saving_pct=100*gain,
                       dual_time_saved_pct_if_uniform_mac=100*(attn*(a/wave-1))/(total+attn*(a/wave-1)))


def main():
    rows=[budget(model,task,b) for model in MODELS for task in TASKS for b in (8,16)]
    with (Path(__file__).resolve().parents[1]/'results/cluster/mobile_budget.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    cases=[r for model in MODELS for task in TASKS for r in mobile_schedules(model,task)]
    with (Path(__file__).resolve().parents[1]/'results/cluster/mobile_slots.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cases[0],lineterminator='\n')
        w.writeheader()
        w.writerows(cases)
    for r in rows:
        if r['kv_bits']==8:
            print(r['model'],r['scenario'],*(round(r[k],4) for k in (
                'weight_matrices_mb','kv_mib','prefix_mib','cold_gmac','warm_gmac','warm_saved_pct',
                'attention_mac_pct','time_saved_pct_if_2pct_faster_attention_only','read_gbps_at_30_tps')))


if __name__=='__main__':
    main()
