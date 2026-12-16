// Each bank is 32 x 64 with one synchronous read/write port. Load entire
// columns before START. The current beat is held through an arbitrary stall.
// Q and U handshakes control K and V stream advancement respectively.
module stationary_kv_sram #(parameter W=4,A=$clog2(128/W)) (
    input wire clk,reset,load,start,take_k,take_v,
    input wire [A-1:0] addr,k_addr,v_addr,
    input wire [16*W-1:0] k_in,v_in,
    output wire [16*W-1:0] k,v
);
    wire read_k=start || (take_k && !(&k_addr));
    wire read_v=start || (take_v && !(&v_addr));
    wire [A-1:0] nk=start ? 0 : k_addr+1'b1;
    wire [A-1:0] nv=start ? 0 : v_addr+1'b1;
    wire [4:0] ak=load ? addr : nk;
    wire [4:0] av=load ? addr : nv;
    wire [W*16-1:0] rk,rv;
    reg fresh_k,fresh_v;
    reg [W*16-1:0] keep_k,keep_v;
    always @(posedge clk) begin
        if(reset) begin fresh_k<=0; fresh_v<=0; end
        else begin
            fresh_k<=read_k;
            fresh_v<=read_v;
            if(fresh_k && !take_k) keep_k<=rk;
            if(fresh_v && !take_v) keep_v<=rv;
        end
    end
    assign k=fresh_k ? rk : keep_k;
    assign v=fresh_v ? rv : keep_v;
    genvar g;
    generate for(g=0;g<W/4;g=g+1) begin: lane_group
        fakeram45_32x64 ks(.clk(clk),.ce_in(!reset && (load || read_k)),
            .we_in(load),.addr_in(ak),.wd_in(k_in[64*g+:64]),
            .w_mask_in(~64'd0),.rd_out(rk[64*g+:64]));
        fakeram45_32x64 vs(.clk(clk),.ce_in(!reset && (load || read_v)),
            .we_in(load),.addr_in(av),.wd_in(v_in[64*g+:64]),
            .w_mask_in(~64'd0),.rd_out(rv[64*g+:64]));
    end endgenerate
`ifdef SRAM_CHECK
    always @(posedge clk) if (!reset && load && (read_k || read_v))
        $fatal(1,"Cannot load active KV column");
`endif
endmodule
