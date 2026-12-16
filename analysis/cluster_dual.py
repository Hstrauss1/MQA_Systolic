"""Two independently primed KV sources and one shared diagonal DMA.

Generalize gap_dual to one additional physical position on the first lane.
Both the equal and unequal cases use a fixed size and a fixed scheduler.
"""
from functools import lru_cache

from gap_dual import (II, D, Q, ROW, EXTRACT, CarryDram, assignments,
                      cold, divup, window)


def partition(n, cols, ii):
    """Preserve the balanced lane ordering, enlarge lane 0, trim the front."""
    b = cols // 2
    order = sorted((hi, lane) for lane, tasks in enumerate(assignments(n, b, ii))
                   for _, hi in tasks)
    work = [[], []]
    for _, lane in reversed(order):
        lo = max(0, n - (b if lane else cols - b))
        work[lane].append((lo, n))
        n = lo
        if not n:
            break
    assert not n
    return [list(reversed(q)) for q in work]


@lru_cache(None)
def final(w, size0, size1, offset0, offset1):
    """Two dedicated 2-row portions of each 4-row FIFO for simultaneous O."""
    d = CarryDram(512, row_bytes=ROW)
    sizes = size0, size1
    assert size1 <= size0 <= size1 + 1 and 2*EXTRACT <= II[w]
    def issue(at, j):
        for sz, base in zip(sizes, [offset0, offset1 + 512]):
            if j < sz:
                done = d.reserve(at, (base+j)*Q, min(2, sz-j)*Q, True)
        return done
    now = 8
    for j in range(0, size0, 2):
        end = now + min(2, size0-j)*II[w]
        if j:
            end = max(end, issue(now, j-2))
        now = end
    last = issue(now, j)
    assert d.write_bytes == sum(sizes)*Q
    return last


def run_dual(n, w, cols, tight=True, trace=None):
    """Price the same source ports, memory service and IO buffers as pairing."""
    ii = II[w]
    assert 2*D//w <= ii
    limits = (cols - cols//2, cols//2)
    q = partition(n, cols, ii)
    groups = [item for lane in q for item in lane]
    assert sum(b-a for a,b in groups) == n
    busy = [sum(b for _, b in lane) for lane in q]
    fill = cold(n)
    for limit, lane in zip(limits, q):
        if not lane:
            continue
        a, b = lane[0]
        fill += window(w, b-a, a%8, -1, 0)
        if b-a < limit and len(lane)>1:
            fill += window(w, limit-(b-a), (lane[1][0]+b-a)%8, -1, 0)
    joint = all(lane and lane[-1][1]-lane[-1][0] == limit
                for lane, limit in zip(q, limits))
    stop = [len(lane)-int(joint) for lane in q]
    end = [0,0]
    pos = [0,0]
    bus = 0
    def service(ready, span, lead):
        # All retirements begin at an integral key slot. In tight mode
        # prefetch input once the prior FIFO is clear. The first response
        # ends exactly when the diagonal starts. Any uncovered prologue
        # delays this lane's start, keeping both FIFOs free for it.
        if tight:
            diagonal = max(ready, bus + divup(lead, ii))
            begin = diagonal*ii - lead
            done = diagonal + divup(span - lead, ii)
        else:
            diagonal = max(bus, ready)
            begin = diagonal*ii
            done = diagonal + int(not finishing) + divup(span, ii)
        assert begin >= bus*ii and done*ii >= begin+span
        return begin,done
    finishing = False
    while pos != stop:
        ready, i = min((end[k]+2+q[k][pos[k]][0], k)
                       for k in range(2) if pos[k]<stop[k])
        a,b = q[i][pos[i]]
        pos[i] += 1
        new = q[i][pos[i]][0]%8 if pos[i]<len(q[i]) else -1
        span = window(w,b-a,new,a%8,ii)
        lead = 8
        if new>=0:
            lead = CarryDram(512,row_bytes=ROW).reserve(8,new*Q,min(4,b-a)*Q,False)
        start, bus = service(ready,span,lead)
        end[i] = bus
        if trace is not None:
            trace.append((start,bus*ii,i,a,b))
    if joint:
        finishing = True
        a,b = q[0][-1]
        x,y = q[1][-1]
        ready = max(end[0]+2+a, end[1]+2+x)
        span = final(w,b-a,y-x,a%8,x%8)
        start,bus = service(ready,span,8)
        if trace is not None:
            trace.extend([(start,bus*ii,2,a,b),(start,bus*ii,2,x,y)])
    assert max(busy) <= bus
    return dict(dual=fill+bus*ii, dual_init=fill, dual_blocks=len(groups),
                dual_source=sum(busy), dual_active_slots=max(busy),
                dual_other_cycles=(bus-max(busy))*ii, dual_busy0=busy[0],
                dual_busy1=busy[1], dual_floor=max(n,divup(sum(busy),2))*ii)
