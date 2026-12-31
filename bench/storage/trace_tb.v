    // Passive sampling, pre-edge like the Wishbone handshake checks.
    always @(posedge sys_clk) if (started>=0 && send==0 && clocks-started<=20273)
        $display("edge %0d,%0d,%0d,%0d,%0d,%0d,%0d",
            clocks-started,core_syncfifo_level,block2mem_syncfifo_level0,clocker_stop,
            interface0_bus_cyc,interface0_bus_ack,sdcard_clk);
