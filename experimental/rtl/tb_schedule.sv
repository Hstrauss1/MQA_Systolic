`timescale 1ns/1ps
// Independent discrete-clock scoreboard for a single representative head.
// No arithmetic or cycle counts imported from Python. Resources are timed
// reservations. All other heads are assumed to have their own datapath.
module tb_schedule;
    integer tick, tokens, groups, overlap, issue_gap, transfer, link_bw;
    integer i, token, unit_id, group_id, slot, vector_time, done, io;
    integer mac_free [0:31];
    integer state_free [0:31];
    integer max_free [0:31];
    integer max_stages, exp_start;
    integer slot_free [0:127];
    integer exp_free, bus_free, score, factors, start_vector;
    integer read_time, last_vector, sent, finish, jobs;
    integer bandwidth, g, x, b, l;
    task automatic simulate(input integer length);
        begin
            tokens = length;
            transfer = (512+bandwidth-1)/bandwidth;
            vector_time = 3*groups;
            io = (16384+bandwidth-1)/bandwidth;
            for(i=0;i<32;i=i+1) begin
                mac_free[i] = 0;
                state_free[i] = 0;
                max_free[i] = 0;
            end
            for(i=0;i<128;i=i+1) slot_free[i] = 0;
            bus_free = io;
            exp_free = 0;
            token = 0;
            last_vector = 0;
            // Try issuing in every cycle. Reject a start if the deterministic
            // future pipeline would collide with any previous reservation.
            for(tick=io;token<tokens;tick=tick+1) begin
                unit_id = token%32;
                group_id = token%groups;
                slot = token%128;
                read_time = tick+transfer;
                score = read_time+128;
                exp_start = score+max_stages;
                factors = exp_start+4;
                start_vector = overlap ? factors : score;
                if(tick>=bus_free && tick>=slot_free[slot] &&
                   read_time>=mac_free[unit_id] && score>=max_free[group_id] &&
                   exp_start>=exp_free &&
                   start_vector>=state_free[group_id]) begin
                    bus_free = read_time;
                    mac_free[unit_id] = score;
                    max_free[group_id] = exp_start;
                    exp_free = exp_start+issue_gap;
                    last_vector = factors+vector_time;
                    state_free[group_id] = last_vector;
                    slot_free[slot] = last_vector+63;
                    token = token+1;
                end
                if(tick>1000000) $fatal(1,"schedule deadlocked");
            end
            // Pay the 63-cycle skew and then move one state at a time.
            done = last_vector+63;
            for(i=1;i<groups;i=i+1) begin
                sent = 0;
                while(sent < 33280) begin
                    sent = sent+link_bw;
                    done = done+1;
                end
                done = done+8+6*groups;
            end
            finish = done+io;
            $display("TIMING,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                     tokens,bandwidth,link_bw,issue_gap,overlap,groups,max_stages,finish);
            jobs = jobs+1;
        end
    endtask
    initial begin
        jobs = 0;
        max_stages = 0;
        for(b=0;b<3;b=b+1) begin
            bandwidth = 32 << (2*b);
            for(l=0;l<2;l=l+1) begin
                link_bw = (l==0) ? 64 : 512;
                for(x=0;x<2;x=x+1) begin
                    issue_gap = (x==0) ? 1 : 4;
                    for(overlap=0;overlap<2;overlap=overlap+1) begin
                        for(g=0;g<6;g=g+1) begin
                            groups = 1<<g;
                            simulate(65);
                            if(l==1 && b==2) simulate(8192);
                        end
                    end
                end
            end
        end
        bandwidth = 512;
        link_bw = 512;
        issue_gap = 4;
        overlap = 1;
        for(max_stages=1;max_stages<=8;max_stages=max_stages+1) begin
            for(g=0;g<6;g=g+1) begin
                groups = 1<<g;
                simulate(8192);
            end
        end
        $display("PASS: %0d timing jobs",jobs);
        $finish;
    end
endmodule
