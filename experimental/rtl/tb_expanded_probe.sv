`timescale 1ns/1ps
// Observe the common paged testbench without modifying the DUT or its driver.
module tb_expanded_probe;
    tb_page driver();
    integer fd,reads=0,writes=0;
    wire [7:0] kr,vr,qr,ur,ex,kw,qw,uw;
    wire [2:0] key=driver.dut.key;
    wire [1:0] pair_index=driver.dut.pair_index;
    wire [15:0] page=driver.pages-driver.dut.pages_left;
    wire [31:0] ticks=driver.t-driver.origin;
    initial fd=$fopen("cache.out","w");
    genvar b,c,s;
    generate
        for(b=0;b<8;b=b+1) begin
            assign kr[b]=driver.dut.cache[b].readk;
            assign vr[b]=driver.dut.cache[b].readv;
            assign kw[b]=driver.dut.cache[b].write;
        end
        for(c=0;c<2;c=c+1) begin
            for(s=0;s<4;s=s+1) begin
                assign qr[2*s+c]=driver.dut.lane[c].slot[s].qr;
                assign ur[2*s+c]=driver.dut.lane[c].slot[s].ur;
                assign ex[2*s+c]=driver.dut.lane[c].slot[s].ex;
                assign qw[2*s+c]=driver.dut.lane[c].slot[s].qw;
                assign uw[2*s+c]=driver.dut.lane[c].slot[s].uw;
            end
            always @(posedge driver.clk) if(!driver.reset && driver.dut.live) begin
                if(driver.dut.valid_u[c])
                    $fwrite(fd,"U %0d %0d %0d %0d %0d %h\n",ticks,page,2*pair_index+c,key,
                            driver.dut.wu,driver.dut.lane[c].next_u);
                if(driver.dut.done_pe[c])
                    $fwrite(fd,"D %0d %0d %0d %0d %h %h %h\n",ticks,page,2*pair_index+c,key,
                            driver.dut.lane[c].pe.score,driver.dut.lane[c].next_m,driver.dut.lane[c].next_l);
            end
        end
    endgenerate
    always @(posedge driver.clk) if(!driver.reset && driver.dut.live) begin
        if(driver.out_valid && (driver.kv_ready || driver.q_ready)) $fatal(1,"I/O overlap");
        if(driver.dut.launch)
            $fwrite(fd,"L %0d %0d %0d %0d %0d\n",ticks,page,pair_index,key,driver.dut.active);
        reads=reads+$countones(kr)+$countones(vr)+$countones(qr)+2*($countones(ur)+$countones(ex));
        writes=writes+2*$countones(kw)+$countones(qw)+2*$countones(uw);
        if(driver.done) $fwrite(fd,"T %0d %0d\n",reads,writes);
    end
endmodule
