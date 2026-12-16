"""Check the proposed query-stationary schedule against observed 1RW activity.

This is an address/beat audit. It does not implement feedback or broadcast.
The input is the memory trace emitted by experimental/rtl/sram_cost.py.
"""
from real_attention import DEST, DESIGNS, PORT, H, KV, D, LOCAL, STATE, divup, write


def audit(w):
    ii = DESIGNS[w][1]
    banks = 3 if w==4 else 4
    beats = D//w
    # Each position gets one read or write per bank per cycle.
    pins = {}
    for row in (DEST.parent/f'sram/w{w}_trace.txt').read_text().splitlines():
        if row.startswith('PIN '):
            _,t,b,ce,we,addr,_ = row.split()
            key = int(t),int(b)
            assert key not in pins
            pins[key] = (int(we),int(addr,16)) if int(ce) else None
    assert len(pins)==13*banks*ii
    # During the dot product, keep Q by suppressing writes. Feed U results
    # back instead of forwarding to the next column. Validate that each
    # location is read before the corresponding write, even across slots.
    q = {(b,16+j) for b in range(2 if w==4 else 4) for j in range(beats//2)}
    u = {(b,j) for b in range(banks)
         for j in range(beats if w==8 or b==2 else beats//2)}
    assert len(q)==32 and len(u)==64 and not q&u
    state = {k:-1 for k in u}
    minimum_slack = ii
    for slot in range(13):
        seen,updated = {},set()
        for pos in range(ii):
            for b in range(banks):
                request = pins[slot*ii+pos,b]
                if request is None:
                    continue
                we,addr = request
                k = (b,addr)
                if not we:
                    assert k not in seen
                    seen[k] = pos
                    if k in u:
                        assert state[k]==slot-1
                elif k in u:
                    assert k in seen and k not in updated
                    beat = addr*2+b if w==4 and b!=2 else addr
                    # PE result availability from the no-stall phase trace.
                    ready = ii-2*beats+2*beat
                    assert ready<=pos<=ready+1
                    assert seen[k]<pos
                    minimum_slack = min(minimum_slack,pos-seen[k])
                    state[k] = slot
                    updated.add(k)
                else:
                    assert k in q
        assert seen.keys()==q|u and updated==u
    # On extraction, one cycle for FP32 max and denominator metadata.
    # Read 128 bits/head/cycle. For w=8, read two banks at a time.
    # Registered macro data goes straight to the output mux, never held
    # across an inactive clock. The first read overlaps metadata transfer.
    extracted = set()
    for t in range(32):
        addresses = ([(2,t),(t%2,t//2)] if w==4 else
                     [(2*(t%2)+j,t//2) for j in range(2)])
        assert len({b for b,_ in addresses})==2
        assert not extracted.intersection(addresses)
        extracted.update(addresses)
    assert extracted==u and H*16<=PORT and divup(STATE,PORT)==33
    # A separate scratch stripe supplies a single interleaved K,V beat
    # (16 or 32 bytes). The read of the next key targets the other store.
    assert beats*4*w==KV and 4*w<=LOCAL and beats+1<=ii
    return dict(lanes=w,interval=ii,banks=banks,slots=13,q_words=len(q),u_words=len(u),
                minimum_read_write_gap=minimum_slack,egress_cycles=33,kv_beats=beats)


if __name__=='__main__':
    results = [audit(w) for w in DESIGNS]
    print(results)
    write(DEST/'bank_audit.csv',results)
