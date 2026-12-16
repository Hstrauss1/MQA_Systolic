"""Compare direct reads and paired SRAM relays side by side on identical cycles."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_cached import PE, OUT, build, check_numeric, save, state, vectors, write_inputs

# Both tops get the same clock, requests and backpressure. The paired testbench
# drives only the original. Its phase, mask, packet-hold and cycle checks stay live.
TB = r"""
module tb_direct;
    tb_cached_pair #(.S(1)) base();
    wire clk=base.clk;
    wire start_ready,kv_ready,q_ready,out_valid,out_meta,out_last,done;
    wire [15:0] q_index,out_index;
    wire [31:0] out_m,out_l;
    wire [127:0] out_u;
    cached_direct direct(
        .clk(clk),.reset(base.reset),.n_tokens(base.n_tokens),.start_valid(base.start_valid),
        .kv_valid(base.kv_valid),.k_in(base.k_in),.v_in(base.v_in),.q_in(base.q_in),
        .q_valid(base.q_valid),.out_ready(base.out_ready),.*);
    wire [7:0] kr,vr;
    genvar i;
    generate for(i=0;i<8;i=i+1) begin : bank
        assign kr[i]=direct.source[i].kr;
        assign vr[i]=direct.source[i].vr;
    end
    for(i=0;i<4;i=i+1) begin : pe
        always @(posedge clk) if(!base.reset && base.enabled[i]) begin
            if(base.dut.take_q && direct.k[i]!==base.k[i]) $fatal(1,"K operand");
            if(base.dut.take_uv && direct.v[i]!==base.v[i]) $fatal(1,"V operand");
        end
    end endgenerate
    integer reads,original,relay_reads,relay_writes,j,r;
    wire [5:0] enable,we;
    genvar c,b;
    generate for(c=0;c<3;c=c+1) begin : link
        for(b=0;b<2;b=b+1) begin : stripe
            assign enable[2*c+b]=base.dut.column[c].synchronous_relay.hop.stripe[b].bank[0].mem.ce_in;
            assign we[2*c+b]=base.dut.column[c].synchronous_relay.hop.stripe[b].bank[0].mem.we_in;
        end
    end endgenerate
    always @(posedge clk) if(!base.reset) begin
        if({start_ready,kv_ready,q_ready,out_valid,done} !==
           {base.start_ready,base.kv_ready,base.q_ready,base.out_valid,base.done})
            $fatal(1,"external handshake timing");
        if(q_ready && q_index!==base.q_index) $fatal(1,"Q tag");
        if(out_valid && {out_index,out_meta,out_last,out_m,out_l,out_u}!==base.packet)
            $fatal(1,"payload or tag disagreement");
        if({direct.slot,direct.launch,direct.take_q,direct.take_uv,direct.key_done} !==
           {base.dut.slot,base.dut.launch,base.dut.take_q,base.dut.take_uv,base.dut.key_done})
            $fatal(1,"internal slot timing");
        if(start_ready && base.start_valid) begin
            reads=0; original=0; relay_reads=0; relay_writes=0;
        end
        for(j=0;j<8;j=j+1) begin
            if(kr[j]) reads=reads+1;
            if(vr[j]) reads=reads+1;
        end
        if(base.dut.source[0].broadcast.read_k || base.dut.source[0].broadcast.read_v)
            original=original+1;
        if(base.dut.source[1].broadcast.read_k || base.dut.source[1].broadcast.read_v)
            original=original+1;
        for(r=0;r<6;r=r+1) if(enable[r]) begin
            if(we[r]) relay_writes=relay_writes+1;
            else relay_reads=relay_reads+1;
        end
        if(out_valid && base.out_ready && out_last && out_index==4)
            $display("COUNTS %0d %0d %0d %0d",reads,original,relay_reads,relay_writes);
    end
endmodule
"""


def test(lib):
    cfg = 4,1,4,8,4
    jobs = [(8,'random',1,i) for i in (1,2,3)]
    jobs += [(8,'random',stall,0) for stall in (0,1,2)] + [(8,'late',0,0),(8,'tie',2,0)]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        wrapper = work/'tb_direct.sv'
        wrapper.write_text(TB)
        cmd,env = build(work,lib,'tb_direct',['sram_model.sv',*PE,'cached_pe.v','cached_store.v',
                'cached_pair.v','cached_direct.v','tb_cached_pair.sv',str(wrapper)])
        write_inputs(work/'cached.in',cfg,jobs)
        res = subprocess.run(cmd,cwd=work,env=env,text=True,capture_output=True)
        if res.returncode or 'PASS' not in res.stdout:
            raise RuntimeError((res.stdout,res.stderr))
        counts = iter(line.split()[1:] for line in res.stdout.splitlines() if line.startswith('COUNTS '))
        lines = iter(line.split() for line in (work/'cached.out').read_text().splitlines() if line)
    rows = []
    for i,(n,case,stall,abort) in enumerate(jobs):
        assert next(lines)==['BEGIN',str(i)]
        line = next(lines)
        if abort:
            while line[0]=='R':
                line = next(lines)
            assert line==['ABORT',str(abort)]
            continue
        received = {}
        for j in (0,1,2,3,7,6,5,4):
            assert line[:2]==['R',str(j)] and len(line)==36
            received[j] = state(line[2:],1,4)
            line = next(lines)
        assert line[0]=='T'
        cycles,kv,steps,mixed,kw,qw,ow,outside,late,active = map(int,line[1:])
        assert kv==256 and steps==10 and active==36
        assert cycles==1667+kw+outside+late
        assert stall or cycles==1667
        actual = np.stack([received[j] for j in range(n)])
        raw,norm = check_numeric(actual,*vectors(n,1,case),4)
        direct,paired,reads,writes = map(int,next(counts))
        assert (direct,paired,reads,writes)==(30*64,12*64,18*64,21*64)
        rows.append(dict(case=case,stalls=stall,cycles=cycles,active_head_keys=active,
            direct_token_reads=direct,paired_token_reads=paired,
            paired_relay_reads=reads,paired_relay_writes=writes,
            cache_fill_writes=512,raw_words=actual.size,max_abs_raw=raw,max_abs_normalized=norm,
            state_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
    assert next(lines,None) is None and next(counts,None) is None
    assert len({r['state_sha256'] for r in rows if r['case']=='random'})==1
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'direct.csv',rows)
    print('PASS paired and direct, 5 full commands, 3 reset aborts, max abs normalized',
          max(r['max_abs_normalized'] for r in rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-library',type=Path)
    test(parser.parse_args().windows_library)
