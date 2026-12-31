/* Accumulate four 64-element integer products per Q4 group.
 * a0: CompactBlock*, a1: PackedInput*, a2: groups, a3: raw[][4].
 * Keep one 8-pair subtotal per input in t0..t3. s0..s3 hold group totals.
 * Only four callee-saved registers are spilled, once per whole matrix row.
 * The C caller checks the sizes and offsets used by this leaf routine. */
#if defined(__riscv) && __riscv_xlen == 32
    .text
    .balign 4
    .global a7_raw_four
    .type a7_raw_four,@function
a7_raw_four:
    beqz a2, .Lret
    addi sp, sp, -16
    sw s0, 0(sp)
    sw s1, 4(sp)
    sw s2, 8(sp)
    sw s3, 12(sp)
    li t4, 10640
    add a4, a1, t4
    add a5, a4, t4
    add a6, a5, t4
    li a7, 0x000f000f

    .macro lane dst, val, index
    .if (\index % 8) == 0
        mul \dst, \val, t4
    .else
        mul \val, \val, t4
        add \dst, \dst, \val
    .endif
    .endm

    .macro pair index
    lbu t4, (4+\index)(a0)
    lw t5, (4*\index)(a1)
    slli t6, t4, 12
    or t4, t4, t6
    and t4, t4, a7
    lw t6, (4*\index)(a4)
    lane t0, t5, \index
    lw t5, (4*\index)(a5)
    lane t1, t6, \index
    lw t6, (4*\index)(a6)
    lane t2, t5, \index
    lane t3, t6, \index
    .endm

    .macro fold dst, src, begin
    .if \begin == 0
        srli \dst, \src, 16
    .else
        srli \src, \src, 16
        add \dst, \dst, \src
    .endif
    .endm

.Lgroup:
    .irp block,0,8,16,24
        .irp column,0,1,2,3,4,5,6,7
            pair (\block+\column)
        .endr
        fold s0,t0,\block
        fold s1,t1,\block
        fold s2,t2,\block
        fold s3,t3,\block
    .endr
    sw s0, 0(a3)
    sw s1, 4(a3)
    sw s2, 8(a3)
    sw s3, 12(a3)
    addi a0, a0, 36
    addi a1, a1, 140
    addi a4, a4, 140
    addi a5, a5, 140
    addi a6, a6, 140
    addi a3, a3, 16
    addi a2, a2, -1
    bnez a2, .Lgroup
    lw s0, 0(sp)
    lw s1, 4(sp)
    lw s2, 8(sp)
    lw s3, 12(sp)
    addi sp, sp, 16
.Lret:
    ret
    .size a7_raw_four,.-a7_raw_four
#endif
#if defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
