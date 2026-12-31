    // Synthetic memory responding to Wishbone reads. When requested, hold off
    // word 32 while the transmitter consumes the first 128 bytes.
    integer tx_words=0, cells=0, block_index=0, answer=-1;
    integer pause=-1, empty=0, word_peak=0, byte_peak=0, accepts=0;
    integer end_tx=-1, short_at=-1;
    assign interface1_bus_err=0;
    assign interface1_bus_dat_r=expected[interface1_bus_adr[13:0]];
    assign interface1_bus_ack=interface1_bus_cyc && interface1_bus_stb &&
        (stall==0 || tx_words!=32 || (pause>=0 && clocks-pause>=stall));

    // Sample driven nibbles *at the modeled card pins*, including the start
    // marker, every CRC bit and the stop marker for each block.
    always @(posedge sdcard_clk) if (started>=0 && send==1) begin
        if (impl_xilinxsdrtristateimpl1_oe_n==0) begin
            if (block_index>=blocks ||
                impl_xilinxsdrtristateimpl1__o!==card[1050*block_index+8+cells])
                $fatal(1,"SD write mismatch at block %0d nibble %0d: %x, expected %x",block_index,cells,
                    impl_xilinxsdrtristateimpl1__o,card[1050*block_index+8+cells]);
            cells=cells+1;
            if (cells==1042) begin
                cells=0;
                block_index=block_index+1;
            end
        end
    end
    // One idle clock, a positive data response token on DAT0, then 8 busy clocks.
    integer replied=0;
    always @(negedge sdcard_clk) if (started>=0 && send==1) begin
        if (replied<block_index) begin
            replied=replied+1;
            answer=0;
        end
        response=4'hf;
        if (answer>=0) begin
            if (answer==1 || answer==2 || answer==4 || (answer>=6 && answer<14))
                response=4'he;
            answer=(answer==14) ? -1 : answer+1;
        end
    end

    always @(posedge sys_clk) if (started>=0 && send==1) begin
        if (interface1_bus_stb && tx_words==32 && pause<0) pause=clocks;
        if (interface1_bus_ack) begin
            if (interface1_bus_we!==0 || interface1_bus_sel!==15 || interface1_bus_adr!==tx_words[29:0]
                || tx_words>=128*blocks) $fatal(1,"transmit address mismatch");
            tx_words=tx_words+1;
        end
        if (int'(mem2block_dma_fifo_level)>word_peak) word_peak=int'(mem2block_dma_fifo_level);
        if (int'(mem2block_syncfifo_level0)>byte_peak) byte_peak=int'(mem2block_syncfifo_level0);
        if (clocker_stop) begin
            empty=empty+1;
            if (short_at<0) short_at=clocks;
        end
        if (dataw_source_source_valid) begin
            if (dataw_source_source_payload_status!=2) $fatal(1,"rejected transfer");
            accepts=accepts+1;
        end
        if (core_data_timeout || core_data_crc || core_data_error) $fatal(1,"write error");
        if (end_tx<0 && core_data_done && core_data_count==blocks) end_tx=clocks;
        if (end_tx>=0 && clocks==end_tx+10) begin
            if (tx_words!=128*blocks || block_index!=blocks || cells!=0 || accepts!=blocks)
               $fatal(1,"incomplete transmission");
            $display("transmit blocks=%0d stall=%0d fault=%0d words=%0d bytes=%0d crc_bytes=%0d crc_error=%0d sys_cycles=%0d max_period=%0d word_peak=%0d dma_peak=%0d held=%0d cycles_to_hold=%0d accepts=%0d",
                 blocks,stall,fault,tx_words,tx_words*4,block_index*8,core_data_crc,end_tx-started,
                 longest,word_peak,byte_peak,empty,short_at<0 ? -1 : short_at-pause,accepts);
            $finish(0);
        end
    end
