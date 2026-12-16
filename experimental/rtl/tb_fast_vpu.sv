`timescale 1ns/1ps
module tb_fast_vpu #(parameter LANES=4);
    localparam B=128/LANES, MAX=256;
    reg clk=0,reset=1,start_valid=0,first=0;
    reg [31:0] score,m_in,l_in;
    reg [LANES*32-1:0] u_in;
    reg [LANES*16-1:0] v;
    wire start_ready,uv_ready,u_valid,meta_valid;
    wire [31:0] m_out,l_out;
    wire [LANES*32-1:0] u_out;
    fast_vpu #(.LANES(LANES)) dut(.*);
    always #3 clk=!clk;
    reg is_first[0:MAX-1];
    reg [31:0] s[0:MAX-1],prev_m[0:MAX-1],prev_l[0:MAX-1];
    reg [31:0] expected_m[0:MAX-1],expected_l[0:MAX-1];
    reg [LANES*32-1:0] old[0:MAX*B-1],expected[0:MAX*B-1];
    reg [LANES*16-1:0] vals[0:MAX*B-1];
    integer arrival[0:MAX-1];
    integer fd,count,i,j,t,mode,issue,uvjob,output_job,ready_at;
    integer input_beat,output_beat,last_end,observed;
    reg want_input,want_output,want_meta;
    initial begin
        fd=$fopen("vpu.in","r");
        if(!fd || $fscanf(fd,"%d",count)!=1 || count<4 || count>MAX) $fatal(1,"input");
        for(i=0;i<count;i=i+1) begin
            if($fscanf(fd,"%d %h %h %h %h %h",is_first[i],s[i],prev_m[i],prev_l[i],
                       expected_m[i],expected_l[i])!=6) $fatal(1,"short command");
            for(j=i*B;j<(i+1)*B;j=j+1)
                if($fscanf(fd,"%h %h %h",old[j],vals[j],expected[j])!=3)
                    $fatal(1,"short beat");
        end
        repeat(2) @(negedge clk);
        // Abort after a second scalar launch while vector work is live.
        reset=0; first=1; score=32'h3f800000; v=0;
        for(t=0;t<B+6;t=t+1) begin
            start_valid=(t==0 || t==B);
            @(negedge clk);
        end
        reset=1; start_valid=0;
        @(negedge clk);
        if(start_ready || meta_valid || uv_ready || u_valid) $fatal(1,"reset failed");
        reset=0;
        for(mode=0;mode<2;mode=mode+1) begin
            // Hold the next score against start_ready in mode 0.
            // Mode 1 leaves a varied number of unoccupied vector cycles.
            arrival[0]=0;
            for(i=1;i<count;i=i+1)
                arrival[i]=arrival[i-1]+B+(mode ? (i*13)%17 : 0);
            issue=0; uvjob=0; output_job=0; ready_at=0; observed=0;
            last_end=arrival[count-1]+12+B;
            for(t=0;t<last_end+4;t=t+1) begin
                start_valid=issue<count && (!mode || t==arrival[issue]);
                first=start_valid ? is_first[issue] : 1'bx;
                score=start_valid ? s[issue] : 'x;
                m_in=start_valid && !first ? prev_m[issue] : 'x;
                l_in=start_valid && !first ? prev_l[issue] : 'x;
                input_beat=uvjob<count ? t-arrival[uvjob]-9 : -1;
                output_beat=output_job<count ? t-arrival[output_job]-12 : -1;
                want_input=input_beat>=0 && input_beat<B;
                want_output=output_beat>=0 && output_beat<B;
                want_meta=input_beat==0;
                u_in=want_input ? old[uvjob*B+input_beat] : 'x;
                v=want_input ? vals[uvjob*B+input_beat] : 'x;
                @(posedge clk);
                if(start_ready!==(t>=ready_at)) $fatal(1,"start cadence t=%0d",t);
                if(uv_ready!==want_input || u_valid!==want_output || meta_valid!==want_meta)
                    $fatal(1,"valid window t=%0d",t);
                if(start_ready && start_valid) begin
                    if(t!=arrival[issue]) $fatal(1,"launch");
                    issue=issue+1; ready_at=t+B;
                end
                if(meta_valid && (m_out!==expected_m[uvjob] || l_out!==expected_l[uvjob]))
                    $fatal(1,"metadata job=%0d M=%h L=%h expected M=%h L=%h",
                           uvjob,m_out,l_out,expected_m[uvjob],expected_l[uvjob]);
                if(uv_ready && input_beat==B-1) uvjob=uvjob+1;
                if(u_valid) begin
                    if(u_out!==expected[output_job*B+output_beat])
                        $fatal(1,"mismatch job=%0d beat=%0d got %h expected %h",
                               output_job,output_beat,u_out,expected[output_job*B+output_beat]);
                    observed=observed+LANES;
                    if(output_beat==B-1) output_job=output_job+1;
                end
                @(negedge clk);
            end
            if(issue!=count || uvjob!=count || output_job!=count || observed!=128*count)
                $fatal(1,"score or vector count");
            $display("PASS lanes=%0d mode=%0d scores=%0d clocks=%0d",LANES,mode,count,last_end);
        end
        $finish;
    end
endmodule
