"""Exhaustive small control checks without compiling RTL. No numerical inputs."""
from check_cached_many import plan


def verify(n,c):
    loads,outputs,slots,spans,pairs = plan(n,c)
    _,_,rolling,_,_ = plan(n,c,roll=True)
    sizes = [min(c,t) for t in reversed(range(n,0,-c))]
    assert len(slots)==len(rolling)-sum(width-2 for width in sizes[-2::-2])
    assert len(rolling)==sum(range(n,0,-c))
    assert pairs==len(sizes)//2 and len(spans)==len(sizes)-pairs
    assert len(set(loads))==len(set(outputs))==n
    overlap = prefetched = direct = 0
    for base,size,paired,slot,prefix,wave,*expected in slots:
        if slot==0:
            stage = -1
            previous = [-1]*c
        assert prefix<n and wave<n
        if min(prefix,wave)>=0:
            assert (prefix^wave)&1
            overlap += 1
        if wave>=0:
            if base%2:
                direct += 1
            else:
                prefetched += 1
        incoming = (wave if base%2 else stage) if paired else -1
        relay = [incoming]+previous[:-1]
        assert all(a==b for a,b in zip(relay,expected) if a>=0)
        for j,k in enumerate(expected):
            if k>=0:
                assert k==(prefix if j<size and slot<=base+j else relay[j])
        previous = relay
        stage = wave
    return len(slots),overlap,prefetched,direct


if __name__=='__main__':
    rows = [verify(n,c) for c in range(2,17) for n in range(1,83)]
    print(f'PASS {len(rows)} scheduling cases with totals for slots, dual reads, '
          f'staged keys, bypass keys {tuple(map(sum,zip(*rows)))}')
