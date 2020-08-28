#ifdef __aarch64__

.text
.align 5
.global IndirectGemmInt8_4x4_dp
#ifndef __APPLE__
.type IndirectGemmInt8_4x4_dp, %function
#endif

// void IndirectGemmInt8_4x4_dp(int8_t *output, int8_t *input, int8_t *weight, int32_t *bias, size_t ksize, size_t ic4,
// size_t oc, size_t offset, int32_t *input_sum, size_t act_min, size_t act_max, size_t out_zp, int32_t *out_multiplier,
// int32_t *shift_before, int32_t *shift_after);
// x0: output, x1: input, x2: weight, x3: bias, x4: kSize, x5: ic4, x6: oc, x7: offset
// we use sdot intrinsic on cores that supports dotprod(Armv8.2-A w/dp or later)
// mrs intrinsic could read system register ID_AA64ISAR0_EL1(or s3_0_c0_c6_0 on Armv8.2-A)
// the 44-48 bits indicates whether dotprod is supported
IndirectGemmInt8_4x4_dp:

    .macro INIT_BIAS
        dup v7.4s, wzr
        cbz x3, InitBias
        ld1 {v7.4s}, [x3]
    InitBias:
        cbz x20, NoSum
        mov x22, x15
        cbz x21, SymSum
        ld1 {v24.4s}, [x22], x23
        ld1 {v25.4s}, [x22], x23
        ld1 {v26.4s}, [x22], x23
        ld1 {v27.4s}, [x22], x23
        b AddSum
    SymSum:
        ld1r {v24.4s}, [x22], #4
        ld1r {v25.4s}, [x22], #4
        ld1r {v26.4s}, [x22], #4
        ld1r {v27.4s}, [x22], #4
    AddSum:
        sub v24.4s, v7.4s, v24.4s
        sub v25.4s, v7.4s, v25.4s
        sub v26.4s, v7.4s, v26.4s
        sub v27.4s, v7.4s, v27.4s
        b InitBiasEnd
    NoSum:
        mov v24.16b, v7.16b
        mov v25.16b, v7.16b
        mov v26.16b, v7.16b
        mov v27.16b, v7.16b
    InitBiasEnd:
    .endm

    // registers v8 ~ v15 must be preserved by a callee across subroutine calls, according to
    // https://github.com/ARM-software/abi-aa/blob/master/aapcs64/aapcs64.rst#simd-and-floating-point-registers
    // r19 ~ r29 should be also preserved
    // whereas our coding style do not permit such amount of parameters
    sub sp, sp, #48
    stp x19, x20, [sp], #16
    stp x21, x22, [sp], #16
    stp x23, x24, [sp], #16

    ldr x15, [sp]
    ldr w8, [sp, #8]
    ldr w9, [sp, #16]
    ldr w16, [sp, #24]
    ldr x17, [sp, #32]
    ldr x18, [sp, #40]
    ldr x19, [sp, #48]
    ldr x20, [sp, #56]
    ldr x21, [sp, #64]

    add x24, x6, #3
    mov x23, #4
    sdiv x23, x24, x23

    mul x5, x4, x5
    mov x4, #1

    LoopOc:
        mov v28.16b, v24.16b
        mov v29.16b, v25.16b
        mov v30.16b, v26.16b
        mov v31.16b, v27.16b

        mov x10, x4
        mov x12, x1

        INIT_BIAS
        Quantization:
            cbnz x21, PerChannel
            ld1r {v2.4s}, [x18]
            ld1r {v3.4s}, [x17]
            ld1r {v4.4s}, [x19]
            b LoopKsize
        PerChannel:
            ld1 {v2.4s}, [x18]
            ld1 {v3.4s}, [x17]
            ld1 {v4.4s}, [x19]

        LoopKsize:

            mov x11, x1
            mov x13, x5

            // as some processors do not support sdot intrinsic, we use instruction word
            // dp support is stilled judged dymaticly, instruction word is just used to ensure compilation
            // according to https://static.docs.arm.com/ddi0596/g/ISA_A64_xml_v86A-2020-03_OPT.pdf
            // the instruction word of sdot vd.4s, vn.16b, vm.4b[index] is
            // 0100 1111 10Lm mmmm 1110 H0nn nnnd dddd
            // mmmmm/nnnnn/ddddd is the number of neon register, HL is the high/low bit of index

            LoopIc:
                // load input for output 1-8
                ld1 {v0.16b}, [x12], #16
                // load weight
                ld1 {v6.16b}, [x2], #16
                sdot v28.4s, v6.16b, v0.4b[0]
                sdot v29.4s, v6.16b, v0.4b[1]
                sdot v30.4s, v6.16b, v0.4b[2]
                sdot v31.4s, v6.16b, v0.4b[3]

                subs x13, x13, #1
                bgt LoopIc

                sqshl v28.4s, v28.4s, v2.4s
                sqshl v29.4s, v29.4s, v2.4s
                sqshl v30.4s, v30.4s, v2.4s
                sqshl v31.4s, v31.4s, v2.4s

                sqrdmulh v28.4s, v28.4s, v3.4s
                sqrdmulh v29.4s, v29.4s, v3.4s
                sqrdmulh v30.4s, v30.4s, v3.4s
                sqrdmulh v31.4s, v31.4s, v3.4s

                and v0.16b, v4.16b, v28.16b
                sshr v0.4s, v0.4s, #31
                sqadd v28.4s, v28.4s, v0.4s
                srshl v28.4s, v28.4s, v4.4s
                and v1.16b, v4.16b, v29.16b
                sshr v1.4s, v1.4s, #31
                sqadd v29.4s, v29.4s, v1.4s
                srshl v29.4s, v29.4s, v4.4s
                and v2.16b, v4.16b, v30.16b
                sshr v2.4s, v2.4s, #31
                sqadd v30.4s, v30.4s, v2.4s
                srshl v30.4s, v30.4s, v4.4s
                and v3.16b, v4.16b, v31.16b
                sshr v3.4s, v3.4s, #31
                sqadd v31.4s, v31.4s, v3.4s
                srshl v31.4s, v31.4s, v4.4s

                dup v5.4s, w16
                add v28.4s, v28.4s, v5.4s
                add v29.4s, v29.4s, v5.4s
                add v30.4s, v30.4s, v5.4s
                add v31.4s, v31.4s, v5.4s

                dup v0.4s, w8
                smax v28.4s, v28.4s, v0.4s
                smax v29.4s, v29.4s, v0.4s
                smax v30.4s, v30.4s, v0.4s
                smax v31.4s, v31.4s, v0.4s

                dup v1.4s, w9
                smin v28.4s, v28.4s, v1.4s
                smin v29.4s, v29.4s, v1.4s
                smin v30.4s, v30.4s, v1.4s
                smin v31.4s, v31.4s, v1.4s

                sqxtn v6.4h, v28.4s
                sqxtn2 v6.8h, v29.4s
                sqxtn v5.8b, v6.8h
                sqxtn v7.4h, v30.4s
                sqxtn2 v7.8h, v31.4s
                sqxtn2 v5.16b, v7.8h
            // prefetching is not prefered while writing results in spite of cache missings
            // you could try prfm pstl2strm
            WriteStart:
                cmp x6, #1
                beq Write1
                cmp x6, #2
                beq Write2
                cmp x6, #3
                beq Write3
                b Write4
            Write1:
                st1 {v5.b}[0], [x11], x7
                st1 {v5.b}[4], [x11], x7
                st1 {v5.b}[8], [x11], x7
                st1 {v5.b}[12], [x11]
                add x0, x0, #1
                b WriteEnd
            Write2:
                st1 {v5.h}[0], [x11], x7
                st1 {v5.h}[2], [x11], x7
                st1 {v5.h}[4], [x11], x7
                st1 {v5.h}[6], [x11]
                add x0, x0, #2
                b WriteEnd
            Write3:
                add x14, x11, #2
                st1 {v5.h}[0], [x11], x7
                st1 {v5.b}[2], [x14], x7
                st1 {v5.h}[2], [x11], x7
                st1 {v5.b}[6], [x14], x7
                st1 {v5.h}[4], [x11], x7
                st1 {v5.b}[10], [x14], x7
                st1 {v5.h}[6], [x11], x7
                st1 {v5.b}[14], [x14], x7
                add x0, x0, #3
                b WriteEnd
            Write4:
                st1 {v5.s}[0], [x11], x7
                st1 {v5.s}[1], [x11], x7
                st1 {v5.s}[2], [x11], x7
                st1 {v5.s}[3], [x11]
                add x0, x0, #4

        WriteEnd:

            subs x10, x10, #1
            bne LoopKsize

        subs x6, x6, #4
        cbz x21, NoChannelForward
        cbz x20, NoSumForward
        add x15, x15, #16
    NoSumForward:
        add x17, x17, #16
        add x18, x18, #16
        add x19, x19, #16
    NoChannelForward:
        cbz x3, NoStepFowrard
        add x3, x3, #16
    NoStepFowrard:
        bgt LoopOc

    sub sp, sp, #48
    ldp x19, x20, [sp], #16
    ldp x21, x22, [sp], #16
    ldp x23, x24, [sp], #16
    ret
#endif
