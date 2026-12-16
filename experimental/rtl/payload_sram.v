`timescale 1ns/1ps
// Buffered linked_pe payload. One registered 1RW access per bank per edge.
// W=4 packs 6144 bits into three banks. W=8 uses four banks for U bandwidth.
module payload_sram #(parameter W=4, A=$clog2(128/W)) (
    input wire clk,reset,start,take_q,take_uv,send_u,
    input wire [A-1:0] rq,ru,wu,
    input wire [16*W-1:0] q_in,
    input wire [32*W-1:0] u_in,
    output wire [16*W-1:0] old_q,
    output reg [32*W-1:0] old_u
);
    localparam QWORDS=W/4, BANKS=(W==4 ? 3 : 4);
    // Prime word zero on start, then read ahead in the opposite parity bank.
    // If the next DOT stalls, hold that result outside the memory.
    wire q_read=start || (take_q && !(&rq));
    wire [A-1:0] q_next=start ? 0 : rq+1'b1;
    reg q_fresh,u_prime,u_fresh;
    reg [16*W-1:0] q_hold;
    wire [16*W-1:0] q_data;
    wire [32*W-1:0] u_data;
    assign old_q=q_fresh ? q_data : q_hold;

    // U uses the idle cycle after DOT for word zero. The overlapped vector
    // phase accepts inputs at most every other clock, allowing a register
    // between SRAM and the multiplier. A simultaneous outgoing beat after a
    // bubble is queued for one edge. No later input can overtake that write.
    wire u_read=u_prime || (take_uv && !(&ru));
    wire [A-1:0] u_next=u_prime ? 0 : ru+1'b1;
    reg pending;
    reg [A-1:0] held_addr;
    reg [32*W-1:0] held_data;
    wire u_write=pending || (send_u && !u_read);
    wire [A-1:0] write_addr=pending ? held_addr : wu;
    wire [32*W-1:0] write_data=pending ? held_data : u_in;
    always @(posedge clk) begin
        if(reset) begin
            q_fresh<=0; u_fresh<=0; u_prime<=0; pending<=0;
        end else begin
            q_fresh<=q_read;
            if(q_fresh && !take_q) q_hold<=q_data;
            u_prime<=take_q && (&rq);
            u_fresh<=u_read;
            if(u_fresh) old_u<=u_data;
            pending<=send_u && u_read;
            if(send_u && u_read) begin held_data<=u_in; held_addr<=wu; end
        end
    end

    wire [63:0] rd [0:BANKS-1];
    genvar g;
    generate
        if(W!=4 && W!=8) begin : invalid_width
            unsupported_payload_sram_width invalid();
        end
        if(W==4) begin : narrow
            assign q_data=rq[0] ? rd[1] : rd[0];
            assign u_data={rd[2],(ru[0] ? rd[1] : rd[0])};
        end else begin : wide
            assign q_data=rq[0] ? {rd[3],rd[2]} : {rd[1],rd[0]};
            assign u_data={rd[3],rd[2],rd[1],rd[0]};
        end
        for(g=0;g<BANKS;g=g+1) begin : bank
            localparam QPAR=g/QWORDS, QLANE=g%QWORDS, ULANE=(W==4 ? g/2 : g);
            wire qr=q_read && (q_next[0]==QPAR);
            wire qw=take_q && (rq[0]==QPAR);
            wire ur=u_read && (W==8 || g==2 || u_next[0]==g);
            wire uw=u_write && (W==8 || g==2 || write_addr[0]==g);
            // The third bank in W=4 is entirely U. Other banks use the
            // upper half for Q, the lower half for U.
            wire [4:0] qa=5'd16 + ((qr ? q_next : rq) >> 1);
            wire [4:0] ua=(ur ? u_next : write_addr) >> ((W==4 && g!=2) ? 1 : 0);
            wire [63:0] wd=qw ? q_in[64*QLANE+:64] : write_data[64*ULANE+:64];
            wire en=!reset && (qr || qw || ur || uw);
            fakeram45_32x64 mem(
                .clk(clk),.ce_in(en),.we_in(qw || uw),
                .addr_in((qr || qw) ? qa : ua),
                .wd_in(wd),.w_mask_in({64{1'b1}}),.rd_out(rd[g])
            );
`ifdef SRAM_CHECK
            integer reads=0,writes=0;
            localparam PER_BANK=(W==4 ? 32 : 24);
            always @(posedge clk) if(!reset) begin
                if((qr && qw) || (ur && uw) || ((qr || qw) && (ur || uw)))
                    $fatal(1,"1RW bank collision");
                if(start) begin reads=0; writes=0; end
                if(en && (qr || ur)) reads=reads+1;
                if(en && (qw || uw)) writes=writes+1;
                if(send_u && (&wu) && (reads!=PER_BANK || writes!=PER_BANK))
                    $fatal(1,"Incorrect access count in bank %0d: %0d reads, %0d writes",g,reads,writes);
            end
`endif
        end
    endgenerate
`ifdef SRAM_CHECK
    always @(posedge clk) if(!reset) begin
        if(pending && (send_u || u_read || start)) $fatal(1,"U skid overflow");
        if(u_fresh && take_uv) $fatal(1,"U consumed before capture");
    end
`endif
endmodule
