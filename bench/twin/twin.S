/* Two Q4C rows times four inputs. a0,a1 point at checked (possibly
 * identical) rows; a2 at interleaved, word-paired activations; a3 is
 * the group count, a4 raw[group][row][lane]. No memory scratch in the loop.
 * Save ra once and use it as the 28th working register. */
#if defined(__riscv) && __riscv_xlen == 32
    .text
    .balign 4
    .global a7_raw_eight
    .type a7_raw_eight,@function
a7_raw_eight:
    beqz a3, .Lempty
    addi sp,sp,-64
    sw ra, 0(sp)
    .irp n,0,1,2,3,4,5,6,7,8,9,10,11
        sw s\n,(4+4*\n)(sp)
    .endr
    li a5,0x000f000f

    /* One activation contributes to both rows before its register is
       released. t4 and t5 contain nibble pairs already 16 bits apart. */
    .macro two_rows i
    .if (\i % 4) == 0
        lw a6,(4+\i)(a0)
        lw a7,(4+\i)(a1)
        lw t6,(4*\i)(a2)
        and t4,a6,a5
        and t5,a7,a5
    .else
        srli t4,a6,(4*(\i%4))
        srli t5,a7,(4*(\i%4))
        lw t6,(4*\i)(a2)
        and t4,t4,a5
        and t5,t5,a5
    .endif
    .if (\i%8)==0
        lw ra,(140+4*\i)(a2)
        mul s8,t6,t4
        mul t0,t6,t5
        lw t6,(280+4*\i)(a2)
        mul s9,ra,t4
        mul t1,ra,t5
        lw ra,(420+4*\i)(a2)
        mul s10,t6,t4
        mul t2,t6,t5
        mul s11,ra,t4
        mul t3,ra,t5
    .else
        mul ra,t6,t4
        mul t6,t6,t5
        add s8,s8,ra
        lw ra,(140+4*\i)(a2)
        add t0,t0,t6
        mul t6,ra,t4
        mul ra,ra,t5
        add s9,s9,t6
        lw t6,(280+4*\i)(a2)
        add t1,t1,ra
        mul ra,t6,t4
        mul t6,t6,t5
        add s10,s10,ra
        lw ra,(420+4*\i)(a2)
        add t2,t2,t6
        mul t6,ra,t4
        mul ra,ra,t5
        add s11,s11,t6
        add t3,t3,ra
    .endif
    .endm

    .macro reduce dst,src,first
    .if \first == 0
        srli \dst,\src,16
    .else
        srli \src,\src,16
        add \dst,\dst,\src
    .endif
    .endm

.Lsum:
    .irp block,0,8,16,24
        .irp col,0,1,2,3,4,5,6,7
            two_rows (\block+\col)
        .endr
        reduce s0,s8,\block
        reduce s1,s9,\block
        reduce s2,s10,\block
        reduce s3,s11,\block
        reduce s4,t0,\block
        reduce s5,t1,\block
        reduce s6,t2,\block
        reduce s7,t3,\block
    .endr
    .irp n,0,1,2,3,4,5,6,7
        sw s\n,(4*\n)(a4)
    .endr
    addi a0,a0,36
    addi a1,a1,36
    addi a2,a2,560
    addi a4,a4,32
    addi a3,a3,-1
    bnez a3,.Lsum
    lw ra, 0(sp)
    .irp n,0,1,2,3,4,5,6,7,8,9,10,11
        lw s\n,(4+4*\n)(sp)
    .endr
    addi sp,sp,64
.Lempty:
    ret
    .size a7_raw_eight,.-a7_raw_eight
#endif
#if defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
