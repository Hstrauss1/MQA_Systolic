// Stationary KV tile. Each active replacement bit names the column processing
// its final query on this slot. The source sends 32 new K/V pairs in order.
// Between successive V reads, the consumed address is free in BOTH banks.
// The next query at this column must belong to the next pass.
module stationary_refill #(
    parameter C=2, H=1, W=4, A=$clog2(128/W)
) (
    input wire clk,reset,start_valid,inject,first,
    input wire [15:0] remaining,
    input wire [C-1:0] load,replace,
    input wire [A-1:0] load_addr,
    input wire [W*16-1:0] k_in,v_in,
    input wire refill_valid,
    output wire refill_ready,
    input wire qk_valid,uv_valid,u_ready,done_ready,
    output wire start_ready,qk_ready,uv_ready,u_valid,done_valid,mismatch,
    input wire [W*16*H-1:0] q_in,
    input wire [W*32*H-1:0] u_in,
    input wire [32*H-1:0] m_in,l_in,
    output wire [W*32*H-1:0] u_out,
    output wire [32*H-1:0] m_out,l_out,
    output wire live,
    output wire [15:0] left
);
    reg [C-1:0] target;
    reg [A-1:0] consumed;
    reg pending;
    wire uv_accept, inner_done;
    assign refill_ready = !reset && pending;
    wire install = refill_valid && refill_ready;
    assign uv_ready = uv_accept && !pending;
    assign done_valid = inner_done && !pending;
    wire take = uv_valid && uv_ready;
    always @(posedge clk) begin
        if (reset) begin
            target<=0;
            pending<=0;
            consumed<=0;
        end else if (start_valid && start_ready) begin
            target<=replace;
            consumed<=0;
            pending<=0;
        end else if (take && |target) begin
            pending<=1;
        end else if (install) begin
            pending<=0;
            consumed<=consumed+1'b1;
        end
    end
    banked_array #(.C(C),.H(H),.W(W),.ISOLATE(1),.SRAM(1)) core(
        .clk(clk),.reset(reset),.start_valid(start_valid),.start_ready(start_ready),
        .inject(inject),.first(first),.remaining(remaining),
        .load(install ? target : load),.load_addr(install ? consumed : load_addr),
        .k_in(k_in),.v_in(v_in),.q_in(q_in),.m_in(m_in),.l_in(l_in),.u_in(u_in),
        .qk_valid(qk_valid),.qk_ready(qk_ready),
        .uv_valid(uv_valid && !pending),.uv_ready(uv_accept),
        .u_valid(u_valid),.u_ready(u_ready),.u_out(u_out),
        .m_out(m_out),.l_out(l_out),.left(left),.live(live),.mismatch(mismatch),
        .done_ready(done_ready && !pending),.done_valid(inner_done)
    );
`ifdef SRAM_CHECK
    always @(posedge clk) if (!reset) begin
        if (start_valid && start_ready && ((replace & (replace-1'b1))!=0 || pending))
            $fatal(1,"overlapping refill requests");
        if (install && (|load || take)) $fatal(1,"refill collision");
        if (done_valid && consumed!=0) $fatal(1,"partial KV row");
    end
`endif
endmodule
