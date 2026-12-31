`timescale 1ns/1ps
module tb_kvfast_vpu #(parameter DELAY=0);
    localparam B=32, MAX=256;
    reg clk=0,reset=1,start_valid=0,first=0,identity=0;
    reg [31:0] score,m_in,l_in;
    reg [127:0] u_in;
    reg [63:0] v;
    wire start_ready,uv_ready,u_valid,meta_valid;
    wire [31:0] m_out,l_out,out_m,out_l;
    wire [127:0] u_out;
    kvfast_vpu #(.DELAY(DELAY)) dut(.*);
    always #3 clk=!clk;
    reg is_first[0:MAX-1],masked[0:MAX-1];
    reg [31:0] s[0:MAX-1],prev_m[0:MAX-1],prev_l[0:MAX-1];
    reg [31:0] next_m[0:MAX-1],next_l[0:MAX-1];
    reg [63:0] metadata[0:MAX-1],vals[0:MAX*B-1];
    reg [127:0] prior[0:MAX*B-1],expected[0:MAX*B-1],target;
    integer arrival[0:MAX-1];
    integer fd,count,i,j,t,mode,issue,meta,reader,writer,ready_at;
    integer read_idx,write_idx,read_word,write_word,last_end,observed;
    reg want_input,want_output,want_meta;
    initial begin
        fd=$fopen("vectors.in","r");
        if(!fd || $fscanf(fd,"%d",count)!=1 || count<4 || count>MAX) $fatal(1,"count");
        for(i=0;i<count;i=i+1) begin
            if($fscanf(fd,"%d %h %h %h %h %h",is_first[i],s[i],prev_m[i],prev_l[i],
                       next_m[i],next_l[i])!=6) $fatal(1,"short command");
            for(j=i*B;j<(i+1)*B;j=j+1)
                if($fscanf(fd,"%h %h %h",prior[j],vals[j],expected[j])!=3)
                    $fatal(1,"short beat");
        end
        $fclose(fd);
        repeat(2) @(negedge clk);
        // Abort while a vector and a subsequent scalar are both active.
        reset=0; first=1; score=32'h3f800000; v=0;
        for(t=0;t<B+6;t=t+1) begin
            start_valid=(t==0 || t==B);
            @(negedge clk);
        end
        reset=1; start_valid=0;
        @(negedge clk);
        if({start_ready,meta_valid,uv_ready,u_valid}!==0) $fatal(1,"reset failed");
        reset=0;
        for(mode=0;mode<4;mode=mode+1) begin
            // Repeat with and without gaps, then add consecutive masked
            // keys. The last fixture has -0 and subnormal input words.
            for(i=0;i<count;i=i+1) begin
                arrival[i]=i==0 ? 0 : arrival[i-1]+B+(mode[0] ? (i*13)%17 : 0);
                masked[i]=mode[1] && (i%7==1 || i%7==2 || i>=count-2);
                metadata[i]=masked[i] ? {prev_m[i],prev_l[i]} : {next_m[i],next_l[i]};
            end
            issue=0; meta=0; reader=0; writer=0; ready_at=0; observed=0;
            last_end=arrival[count-1]+12+DELAY+B;
            for(t=0;t<last_end+4;t=t+1) begin
                start_valid=issue<count && (!mode[0] || t==arrival[issue]);
                identity=start_valid ? masked[issue] : 1'bx;
                first=start_valid ? is_first[issue] && !identity : 1'bx;
                score=start_valid && !identity ? s[issue] : 'x;
                m_in=start_valid && !first ? prev_m[issue] : 'x;
                l_in=start_valid && !first ? prev_l[issue] : 'x;
                read_idx=reader<count ? t-arrival[reader]-9-DELAY : -1;
                write_idx=writer<count ? t-arrival[writer]-12-DELAY : -1;
                read_word=reader*B+read_idx;
                write_word=writer*B+write_idx;
                want_input=read_idx>=0 && read_idx<B;
                want_output=write_idx>=0 && write_idx<B;
                want_meta=meta<count && t==arrival[meta]+9;
                u_in=want_input && (!is_first[reader] || masked[reader]) ? prior[read_word] : 'x;
                v=want_input && !masked[reader] ? vals[read_word] : 'x;
                @(posedge clk);
                if(start_ready!==(t>=ready_at)) $fatal(1,"start cadence t=%0d",t);
                if(uv_ready!==want_input || u_valid!==want_output || meta_valid!==want_meta)
                    $fatal(1,"valid window t=%0d",t);
                if(start_ready && start_valid) begin
                    if(t!=arrival[issue]) $fatal(1,"unexpected launch");
                    issue=issue+1; ready_at=t+B;
                end
                if(meta_valid) begin
                    if({m_out,l_out}!==metadata[meta])
                        $fatal(1,"scalar %0d got %h expected %h",meta,{m_out,l_out},metadata[meta]);
                    meta=meta+1;
                end
                if(uv_ready && read_idx==B-1) reader=reader+1;
                if(u_valid) begin
                    target=masked[writer] ? prior[write_word] : expected[write_word];
                    if({out_m,out_l}!==metadata[writer])
                        $fatal(1,"misaligned metadata job=%0d beat=%0d",writer,write_idx);
                    if(u_out!==target)
                        $fatal(1,"job=%0d beat=%0d got %h expected %h",writer,write_idx,u_out,target);
                    observed=observed+4;
                    if(write_idx==B-1) writer=writer+1;
                end
                @(negedge clk);
            end
            if(issue!=count || meta!=count || reader!=count || writer!=count || observed!=128*count)
                $fatal(1,"scalar or vector count");
            $display("PASS delay=%0d gaps=%0d masks=%0d scores=%0d clocks=%0d",
                     DELAY,mode[0],mode[1],count,last_end);
        end
        $finish;
    end
endmodule
