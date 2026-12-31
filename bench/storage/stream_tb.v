// Isolated SD data phase. Ideal register behavior at the pads.
// All included combinational logic, FIFO memories and sequential logic are
// selected by phy.py from a digest-pinned, already generated synthesis input.
`default_nettype none
module FDCE(input wire C, CE, CLR, D, output reg Q);
    always @(posedge C or posedge CLR) if (CLR) Q<=0; else if (CE) Q<=D;
endmodule
module IDDR #(parameter DDR_CLK_EDGE="SAME_EDGE")
   (input wire C, CE, D, R, S, output reg Q1, Q2);
    // Only Q1 is in the datapath. Q2 is unconnected in the original build.
    always @(posedge C) if (CE) Q1<=R ? 0 : S ? 1 : D;
    always @(negedge C) if (CE) Q2<=D;
endmodule

module testbench;
    reg sys_clk=0;
    wire sdcard_clk;
    always #5 sys_clk=~sys_clk;
    // EXTRACTED
    integer blocks, stall, fault, send;
    integer clocks=0, held=0, rx=0, dma=0, nibbles=0;
    integer words=0, started=-1, last_edge=-1, longest=0, first_hold=-1;
    integer first_word=-1, last_word=-1, blocked_at=-1;
    integer total=0, dropped=0, crc_events=0, finish=-1;
    reg [3:0] data=4'hf;
    reg [3:0] card[0:134399];
    reg [31:0] expected[0:16383];
    reg [3:0] response=4'hf;
    assign impl_xilinxsdrtristateimpl1__i=(impl_xilinxsdrtristateimpl1_oe_n==0) ?
        impl_xilinxsdrtristateimpl1__o : (send==1 ? response : data);
    // TRANSMIT_CHECKS
    assign sdpads_cmd_i=1;
    assign interface0_bus_err=0;
    assign interface0_bus_ack=interface0_bus_cyc && interface0_bus_stb &&
         (stall==0 || (blocked_at>=0 && clocks-blocked_at>=stall));
    initial begin
        if (!$value$plusargs("blocks=%d",blocks) || !$value$plusargs("stall=%d",stall) ||
            !$value$plusargs("fault=%d",fault) || !$value$plusargs("send=%d",send)) $fatal(1,"invalid arguments");
        $readmemh("card.hex",card,0,1050*blocks-1);
        $readmemh("words.hex",expected,0,128*blocks-1);
        clocker_storage=3;
        core_block_length_storage=512;
        core_block_count_storage=blocks;
        block2mem_wishbonedmawriter_length_storage=blocks*512;
        mem2block_dma_length_storage=blocks*512;
        repeat (16) @(negedge sys_clk);
        block2mem_wishbonedmawriter_enable_storage=(send==0);
        repeat (8) @(negedge sys_clk);
        // A command has completed. No host software, command or card busy time.
        subfragments_sdcore_state=(send==1) ? 3 : 4;
        mem2block_dma_enable_storage=(send==1);
        started=clocks;
    end

    // Advance the emulated card only at falling edges of its clock, never on
    // the system clock. The same reference words are used under every stall.
    always @(negedge sdcard_clk) if (started>=0 && send==0) begin
        if (nibbles<1050*blocks) begin
            data=card[nibbles];
            nibbles=nibbles+1;
        end else data=15;
    end
    always @(posedge sdcard_clk) if (started>=0 && nibbles<=1050*blocks) begin
        if (last_edge>=0) begin
            if (clocks-last_edge<4) $fatal(1,"short SD period");
            if (clocks-last_edge>longest) longest=clocks-last_edge;
        end
        last_edge=clocks;
    end

    // Sample handshakes before the active edge updates the original registers.
    always @(posedge sys_clk) begin
        if (started>=0 && send==0) begin
            if (clocker_stop) begin
                held=held+1;
                if (first_hold<0) first_hold=clocks;
            end
            if (int'(core_syncfifo_level)>rx) rx=int'(core_syncfifo_level);
            if (int'(block2mem_syncfifo_level0)>dma) dma=int'(block2mem_syncfifo_level0);
            if (datar_source_source_valid && datar_source_source_ready) begin
                total=total+1;
                if (datar_source_source_payload_drop) dropped=dropped+1;
                if (datar_source_source_payload_status==5) crc_events=crc_events+1;
            end
            if (interface0_bus_cyc && interface0_bus_stb && blocked_at<0) blocked_at=clocks;
            if (interface0_bus_ack) begin
                if (interface0_bus_we!==1 || interface0_bus_sel!==15 ||
                    interface0_bus_adr!==words[29:0] || words>=128*blocks ||
                    interface0_bus_dat_w!==expected[words])
                    $fatal(1,"DMA word %0d address=%0d seen=%08x expected=%08x",
                           words,interface0_bus_adr,interface0_bus_dat_w,expected[words]);
                if (first_word<0) first_word=clocks;
                words=words+1;
                last_word=clocks;
            end
            if (core_data_timeout || block2mem_wishbonedmawriter_error) $fatal(1,"transfer error");
            if (finish<0 && block2mem_wishbonedmawriter_done_status && core_data_done &&
                core_data_count==blocks) finish=clocks;
            if (finish>=0 && clocks==finish+10) begin
                if (words!=128*blocks || total!=520*blocks || dropped!=8*blocks ||
                    (core_data_crc!==fault[0]) || ((crc_events!=0)!=fault[0]))
                    $fatal(1,"totals or CRC flags: words %0d total %0d drop %0d crc %0d",
                         words,total,dropped,core_data_crc);
                $display("stream blocks=%0d stall=%0d fault=%0d words=%0d bytes=%0d crc_bytes=%0d crc_error=%0d sys_cycles=%0d max_period=%0d rx_peak=%0d dma_peak=%0d held=%0d cycles_to_hold=%0d first_ack=%0d last_ack=%0d",
                    blocks,stall,fault,words,total-dropped,dropped,core_data_crc,finish-started,
                    longest,rx,dma,held,first_hold<0 ? -1 : first_hold-blocked_at,
                    first_word-started,last_word-started);
                $finish(0);
            end
        end
        if (clocks>600000) $fatal(1,"timed out: words %0d total %0d",words,total);
    end
    always @(negedge sys_clk) clocks<=clocks+1;
endmodule
`default_nettype wire
