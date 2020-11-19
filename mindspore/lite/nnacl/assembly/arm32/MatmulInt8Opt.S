#ifdef ENABLE_ARM32

.text
.align 5
.global MatmulInt8Opt
#ifndef __APPLE__
.type MatmulInt8Opt, %function
#endif

//void MatmulInt8Opt(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep, const int *a_sums,
//                   const int *bias, int act_min, int act_max, int out_zp, int32_t *multiplier, int32_t *left_shift,
//                   int32_t *right_shift, size_t stride, size_t filter_peroc)

// #-48: a(left matrix ptr)
// #-44: b(right matrix ptr)
// #-40: out ptr
// #-36: row
// #0: col
// #4: deep
// #8: a_sums
// #12: bias
// #16: act_min
// #20: act_max
// #24: out_zp
// #28: multiplier
// #32: left_shift
// #36: right_shift
// #40: stride
// #44: filter_peroc

MatmulInt8Opt:
  push {r0-r8, r10, r11, lr}
  vpush {q4-q7}
  add sp, sp, #112

  ldr lr, [sp, #32]
  vmov.32 d12[0], lr
  ldr lr, [sp, #28]
  vmov.32 d12[1], lr
  ldr lr, [sp, #36]
  vmov.32 d13[0], lr
  ldr r5, [sp, #4]
  mov lr, #4
  mul lr, lr, r5 // lhs step
  vmov.32 d14[0], lr
  mov lr, #4
  ldr r8, [sp, #40]
  mul lr, lr, r8 // dst step
  vmov.32 d14[1], lr
  ldr lr, [sp, #44]
  cmp lr, #0
  beq LoopRow
  mov lr, #28
  add lr, lr, r8, lsl #2
  bic lr, lr, #28 // input_sum step, UP_ROUND by 8
  vmov.32 d15[0], lr
  mov r8, #4
  mul lr, lr, r8
  vmov.32 d15[1], lr

LoopRow:
    ldr r1, [sp, #-44] // reload rhs ptr
    ldr r4, [sp] // reload rhs col
    ldr r7, [sp, #12] // reload bias ptr
    ldr r6, [sp, #8] // reload input_sum ptr
    ldr r2, [sp, #-40] // reload dst ptr

    LoopCol:
        mov r8, r2 // reload dst ptr
        ldr r0, [sp, #-48] // reload lhs ptr
        ldr r5, [sp, #4] // reload depth

        cmp r4, #4
        ble LoopDepthStartHalf

        LoopDepthStart:
            vld1.8 d4, [r1]!
            vmovl.s8 q1, d4
            vld1.32 {d5[0]}, [r0]!
            vmovl.s8 q0, d5
            vmull.s16 q8, d2, d0[0]
            vmull.s16 q9, d3, d0[0]
            vmull.s16 q10, d2, d0[1]
            vmull.s16 q11, d3, d0[1]
            vmull.s16 q12, d2, d0[2]
            vmull.s16 q13, d3, d0[2]
            vmull.s16 q14, d2, d0[3]
            vmull.s16 q15, d3, d0[3]

            subs r5, r5, #1
            beq Bias

        LoopDepth:
            vld1.8 d4, [r1]!
            vmovl.s8 q1, d4
            vld1.32 {d5[0]}, [r0]!
            vmovl.s8 q0, d5
            vmlal.s16 q8, d2, d0[0]
            vmlal.s16 q9, d3, d0[0]
            vmlal.s16 q10, d2, d0[1]
            vmlal.s16 q11, d3, d0[1]
            vmlal.s16 q12, d2, d0[2]
            vmlal.s16 q13, d3, d0[2]
            vmlal.s16 q14, d2, d0[3]
            vmlal.s16 q15, d3, d0[3]

            subs r5, r5, #1
            bgt LoopDepth

        Bias:
            cmp r7, #0
            beq NoReadBias
            vld1.32 {q0-q1}, [r7]!
            vadd.s32 q8, q8, q0
            vadd.s32 q9, q9, q1
            vadd.s32 q10, q10, q0
            vadd.s32 q11, q11, q1
            vadd.s32 q12, q12, q0
            vadd.s32 q13, q13, q1
            vadd.s32 q14, q14, q0
            vadd.s32 q15, q15, q1

        NoReadBias:
            ldr lr, [sp, #44]
            cmp lr, #0
            bne PerChannel
            vld1.32 {q0[]}, [r6]!
            vld1.32 {q1[]}, [r6]!
            vld1.32 {q2[]}, [r6]!
            vld1.32 {q3[]}, [r6]!

            vsub.s32 q8, q8, q0
            vsub.s32 q9, q9, q0
            vsub.s32 q10, q10, q1
            vsub.s32 q11, q11, q1
            vsub.s32 q12, q12, q2
            vsub.s32 q13, q13, q2
            vsub.s32 q14, q14, q3
            vsub.s32 q15, q15, q3

            ldr lr, [sp, #32]
            vld1.32 {d0[]}, [lr]
            vmov d1, d0
            vmov q1, q0
            ldr lr, [sp, #28]
            vld1.32 {d4[]}, [lr]
            vmov d5, d4
            vmov q3, q2
            ldr lr, [sp, #36]
            vld1.32 {d8[]}, [lr]
            vmov d9, d8
            vmov q5, q4

            b Quantization

        PerChannel:
            vmov.32 r10, d15[0]
            mov r11, r6
            add r6, r6, #32
            vld1.32 {q0-q1}, [r11], r10
            vld1.32 {q2-q3}, [r11], r10
            vsub.s32 q8, q8, q0
            vsub.s32 q9, q9, q1
            vsub.s32 q10, q10, q2
            vsub.s32 q11, q11, q3
            vld1.32 {q0-q1}, [r11], r10
            vld1.32 {q2-q3}, [r11]
            vsub.s32 q12, q12, q0
            vsub.s32 q13, q13, q1
            vsub.s32 q14, q14, q2
            vsub.s32 q15, q15, q3

            vmov.32 lr, d12[0]
            vld1.32 {q0-q1}, [lr]!
            vmov.32 d12[0], lr
            vmov.32 lr, d12[1]
            vld1.32 {q2-q3}, [lr]!
            vmov.32 d12[1], lr
            vmov.32 lr, d13[0]
            vld1.32 {q4-q5}, [lr]!
            vmov.32 d13[0], lr

        Quantization:
            vshl.s32 q8, q8, q0
            vshl.s32 q9, q9, q1
            vshl.s32 q10, q10, q0
            vshl.s32 q11, q11, q1
            vshl.s32 q12, q12, q0
            vshl.s32 q13, q13, q1
            vshl.s32 q14, q14, q0
            vshl.s32 q15, q15, q1

            vqrdmulh.s32 q8, q8, q2
            vqrdmulh.s32 q9, q9, q3
            vqrdmulh.s32 q10, q10, q2
            vqrdmulh.s32 q11, q11, q3
            vqrdmulh.s32 q12, q12, q2
            vqrdmulh.s32 q13, q13, q3
            vqrdmulh.s32 q14, q14, q2
            vqrdmulh.s32 q15, q15, q3

            vand q0, q4, q8
            vshr.s32 q0, q0, #31
            vqadd.s32 q8, q8, q0
            vrshl.s32 q8, q8, q4
            vand q1, q5, q9
            vshr.s32 q1, q1, #31
            vqadd.s32 q9, q9, q1
            vrshl.s32 q9, q9, q5

            vand q2, q4, q10
            vshr.s32 q2, q2, #31
            vqadd.s32 q10, q10, q2
            vrshl.s32 q10, q10, q4
            vand q3, q5, q11
            vshr.s32 q3, q3, #31
            vqadd.s32 q11, q11, q3
            vrshl.s32 q11, q11, q5

            vand q0, q4, q12
            vshr.s32 q0, q0, #31
            vqadd.s32 q12, q12, q0
            vrshl.s32 q12, q12, q4
            vand q1, q5, q13
            vshr.s32 q1, q1, #31
            vqadd.s32 q13, q13, q1
            vrshl.s32 q13, q13, q5

            vand q2, q4, q14
            vshr.s32 q2, q2, #31
            vqadd.s32 q14, q14, q2
            vrshl.s32 q14, q14, q4
            vand q3, q5, q15
            vshr.s32 q3, q3, #31
            vqadd.s32 q15, q15, q3
            vrshl.s32 q15, q15, q5

            // zp
            ldr lr, [sp, #24]
            vdup.32 q0, lr
            vadd.i32 q8, q8, q0
            vadd.i32 q9, q9, q0
            vadd.i32 q10, q10, q0
            vadd.i32 q11, q11, q0
            vadd.i32 q12, q12, q0
            vadd.i32 q13, q13, q0
            vadd.i32 q14, q14, q0
            vadd.i32 q15, q15, q0

            // min
            ldr lr, [sp, #16]
            vdup.32 q1, lr
            vmax.s32 q8, q8, q1
            vmax.s32 q9, q9, q1
            vmax.s32 q10, q10, q1
            vmax.s32 q11, q11, q1
            vmax.s32 q12, q12, q1
            vmax.s32 q13, q13, q1
            vmax.s32 q14, q14, q1
            vmax.s32 q15, q15, q1

            // max
            ldr lr, [sp, #20]
            vdup.32 q2, lr
            vmin.s32 q8, q8, q2
            vmin.s32 q9, q9, q2
            vmin.s32 q10, q10, q2
            vmin.s32 q11, q11, q2
            vmin.s32 q12, q12, q2
            vmin.s32 q13, q13, q2
            vmin.s32 q14, q14, q2
            vmin.s32 q15, q15, q2

            vqmovn.s32 d0, q8
            vqmovn.s32 d1, q9
            vqmovn.s16 d8, q0
            vqmovn.s32 d2, q10
            vqmovn.s32 d3, q11
            vqmovn.s16 d9, q1

            vqmovn.s32 d4, q12
            vqmovn.s32 d5, q13
            vqmovn.s16 d10, q2
            vqmovn.s32 d6, q14
            vqmovn.s32 d7, q15
            vqmovn.s16 d11, q3

            b WriteStart

        LoopDepthStartHalf:
            vld1.8 d4, [r1]!
            vmovl.s8 q1, d4
            vld1.32 {d5[0]}, [r0]!
            vmovl.s8 q0, d5
            vmlal.s16 q8, d2, d0[0]
            vmlal.s16 q10, d2, d0[1]
            vmlal.s16 q12, d2, d0[2]
            vmlal.s16 q14, d2, d0[3]

            subs r5, r5, #1
            beq BiasHalf

        LoopDepthHalf:
            vld1.8 d4, [r1]!
            vmovl.s8 q1, d4
            vld1.32 {d5[0]}, [r0]!
            vmovl.s8 q0, d5
            vmlal.s16 q8, d2, d0[0]
            vmlal.s16 q10, d2, d0[1]
            vmlal.s16 q12, d2, d0[2]
            vmlal.s16 q14, d2, d0[3]

            subs r5, r5, #1
            bgt LoopDepthHalf

        BiasHalf:
            cmp r7, #0
            beq NoReadBias
            vld1.32 {q0-q1}, [r7]!
            vadd.s32 q8, q8, q0
            vadd.s32 q10, q10, q0
            vadd.s32 q12, q12, q0
            vadd.s32 q14, q14, q0

        NoReadBiasHalf:
            ldr lr, [sp, #44]
            cmp lr, #0
            bne PerChannelHalf
            vld1.32 {q0[]}, [r6]!
            vld1.32 {q1[]}, [r6]!
            vld1.32 {q2[]}, [r6]!
            vld1.32 {q3[]}, [r6]!

            vsub.s32 q8, q8, q0
            vsub.s32 q10, q10, q1
            vsub.s32 q12, q12, q2
            vsub.s32 q14, q14, q3

            ldr lr, [sp, #32]
            vld1.32 {d0[]}, [lr]
            vmov d1, d0
            ldr lr, [sp, #28]
            vld1.32 {d4[]}, [lr]
            vmov d5, d4
            ldr lr, [sp, #36]
            vld1.32 {d8[]}, [lr]
            vmov d9, d8

        PerChannelHalf:
            vmov.32 r10, d15[0]
            mov r11, r6
            add r6, r6, #32
            vld1.32 {q0-q1}, [r11], r10
            vld1.32 {q2-q3}, [r11], r10
            vsub.s32 q8, q8, q0
            vsub.s32 q10, q10, q2
            vld1.32 {q0-q1}, [r11], r10
            vld1.32 {q2-q3}, [r11]
            vsub.s32 q12, q12, q0
            vsub.s32 q14, q14, q2

            vmov.32 lr, d12[0]
            vld1.32 {q0-q1}, [lr]!
            vmov.32 d12[0], lr
            vmov.32 lr, d12[1]
            vld1.32 {q2-q3}, [lr]!
            vmov.32 d12[1], lr
            vmov.32 lr, d13[0]
            vld1.32 {q4-q5}, [lr]!
            vmov.32 d13[0], lr

        QuantizationHalf:
            vshl.s32 q8, q8, q0
            vshl.s32 q10, q10, q0
            vshl.s32 q12, q12, q0
            vshl.s32 q14, q14, q0

            vqrdmulh.s32 q8, q8, q2
            vqrdmulh.s32 q10, q10, q2
            vqrdmulh.s32 q12, q12, q2
            vqrdmulh.s32 q14, q14, q2

            vand q0, q4, q8
            vshr.s32 q0, q0, #31
            vqadd.s32 q8, q8, q0
            vrshl.s32 q8, q8, q4

            vand q1, q4, q10
            vshr.s32 q1, q1, #31
            vqadd.s32 q10, q10, q1
            vrshl.s32 q10, q10, q4

            vand q2, q4, q12
            vshr.s32 q2, q2, #31
            vqadd.s32 q12, q12, q2
            vrshl.s32 q12, q12, q4

            vand q3, q4, q14
            vshr.s32 q3, q3, #31
            vqadd.s32 q14, q14, q3
            vrshl.s32 q14, q14, q4

            // zp
            ldr lr, [sp, #24]
            vdup.32 q0, lr
            vadd.i32 q8, q8, q0
            vadd.i32 q10, q10, q0
            vadd.i32 q12, q12, q0
            vadd.i32 q14, q14, q0

            // min
            ldr lr, [sp, #16]
            vdup.32 q1, lr
            vmax.s32 q8, q8, q1
            vmax.s32 q10, q10, q1
            vmax.s32 q12, q12, q1
            vmax.s32 q14, q14, q1

            // max
            ldr lr, [sp, #20]
            vdup.32 q2, lr
            vmin.s32 q8, q8, q2
            vmin.s32 q10, q10, q2
            vmin.s32 q12, q12, q2
            vmin.s32 q14, q14, q2

            vqmovn.s32 d0, q8
            vqmovn.s16 d8, q0
            vqmovn.s32 d2, q10
            vqmovn.s16 d9, q1

            vqmovn.s32 d4, q12
            vqmovn.s16 d10, q2
            vqmovn.s32 d6, q14
            vqmovn.s16 d11, q3

        WriteStart:
            ldr r10, [sp, #40]
            cmp r4, #1
            beq Write1
            cmp r4, #2
            beq Write2
            cmp r4, #3
            beq Write3
            cmp r4, #4
            beq Write4
            cmp r4, #5
            beq Write5
            cmp r4, #6
            beq Write6
            cmp r4, #7
            beq Write7
            b Write8

        Write1:
            add r2, r2, #1
            vst1.8 {d8[0]}, [r8], r10
            cmp r3, #1
            beq WriteEnd
            vst1.8 {d9[0]}, [r8], r10
            cmp r3, #2
            beq WriteEnd
            vst1.8 {d10[0]}, [r8], r10
            cmp r3, #3
            beq WriteEnd
            vst1.8 {d11[0]}, [r8], r10
            b WriteEnd
        Write2:
            add r2, r2, #2
            vst1.16 {d8[0]}, [r8], r10
            cmp r3, #1
            beq WriteEnd
            vst1.16 {d9[0]}, [r8], r10
            cmp r3, #2
            beq WriteEnd
            vst1.16 {d10[0]}, [r8], r10
            cmp r3, #3
            beq WriteEnd
            vst1.16 {d11[0]}, [r8], r10
            b WriteEnd
        Write3:
            add r2, r2, #3
            add r5, r8, #2
            vst1.16 {d8[0]}, [r8], r10
            vst1.8 {d8[2]}, [r5], r10
            cmp r3, #1
            beq WriteEnd
            vst1.16 {d9[0]}, [r8], r10
            vst1.8 {d9[2]}, [r5], r10
            cmp r3, #2
            beq WriteEnd
            vst1.16 {d10[0]}, [r8], r10
            vst1.8 {d10[2]}, [r5], r10
            cmp r3, #3
            beq WriteEnd
            vst1.16 {d11[0]}, [r8], r10
            vst1.8 {d11[2]}, [r5], r10
            b WriteEnd
        Write4:
            add r2, r2, #4
            vst1.32 {d8[0]}, [r8], r10
            cmp r3, #1
            beq WriteEnd
            vst1.32 {d9[0]}, [r8], r10
            cmp r3, #2
            beq WriteEnd
            vst1.32 {d10[0]}, [r8], r10
            cmp r3, #3
            beq WriteEnd
            vst1.32 {d11[0]}, [r8], r10
            b WriteEnd
        Write5:
            add r2, r2, #5
            add r5, r8, #4
            vst1.32 {d8[0]}, [r8], r10
            vst1.8 {d8[4]}, [r5], r10
            cmp r3, #1
            beq WriteEnd
            vst1.32 {d9[0]}, [r8], r10
            vst1.8 {d9[4]}, [r5], r10
            cmp r3, #2
            beq WriteEnd
            vst1.32 {d10[0]}, [r8], r10
            vst1.8 {d10[4]}, [r5], r10
            cmp r3, #3
            beq WriteEnd
            vst1.32 {d11[0]}, [r8], r10
            vst1.8 {d11[4]}, [r5], r10
            b WriteEnd
        Write6:
            add r2, r2, #6
            add r5, r8, #4
            vst1.32 {d8[0]}, [r8], r10
            vst1.16 {d8[2]}, [r5], r10
            cmp r3, #1
            beq WriteEnd
            vst1.32 {d9[0]}, [r8], r10
            vst1.16 {d9[2]}, [r5], r10
            cmp r3, #2
            beq WriteEnd
            vst1.32 {d10[0]}, [r8], r10
            vst1.16 {d10[2]}, [r5], r10
            cmp r3, #3
            beq WriteEnd
            vst1.32 {d11[0]}, [r8], r10
            vst1.16 {d11[2]}, [r5], r10
            b WriteEnd
        Write7:
            add r2, r2, #7
            add r5, r8, #4
            add lr, r8, #6
            vst1.32 {d8[0]}, [r8], r10
            vst1.16 {d8[2]}, [r5], r10
            vst1.8 {d8[6]}, [lr], r10
            cmp r3, #1
            beq WriteEnd
            vst1.32 {d9[0]}, [r8], r10
            vst1.16 {d9[2]}, [r5], r10
            vst1.8 {d9[6]}, [lr], r10
            cmp r3, #2
            beq WriteEnd
            vst1.32 {d10[0]}, [r8], r10
            vst1.16 {d10[2]}, [r5], r10
            vst1.8 {d10[6]}, [lr], r10
            cmp r3, #3
            beq WriteEnd
            vst1.32 {d11[0]}, [r8], r10
            vst1.16 {d11[2]}, [r5], r10
            vst1.8 {d11[6]}, [lr], r10
            b WriteEnd
        Write8:
            add r2, r2, #8
            vst1.64 {d8}, [r8], r10
            cmp r3, #1
            beq WriteEnd
            vst1.64 {d9}, [r8], r10
            cmp r3, #2
            beq WriteEnd
            vst1.64 {d10}, [r8], r10
            cmp r3, #3
            beq WriteEnd
            vst1.64 {d11}, [r8], r10

    WriteEnd:
        cmp r4, #8
        ble LoopColEnd
        sub r4, r4, #8
        ldr lr, [sp, #44]
        cmp lr, #0
        bne NoResetSum
        ldr r6, [sp, #8]
    NoResetSum:
        b LoopCol

LoopColEnd:
    cmp r3, #4
    ble LoopRowEnd
    sub r3, r3, #4
    ldr lr, [sp, #32]
    vmov.32 d12[0], lr
    ldr lr, [sp, #28]
    vmov.32 d12[1], lr
    ldr lr, [sp, #36]
    vmov.32 d13[0], lr
    ldr lr, [sp, #44]
    cmp lr, #0
    beq PerLayerStep
    ldr lr, [sp, #8]
    vmov.32 r10, d15[1]
    add lr, lr, r10
    str lr, [sp, #8]
    b NoStep
PerLayerStep:
    ldr lr, [sp, #8]
    add lr, lr, #16
    str lr, [sp, #8]
NoStep:
    ldr r0, [sp, #-48] 
    vmov.32 lr, d14[0]
    add r0, r0, lr
    str r0, [sp, #-48]
    ldr r2, [sp, #-40] 
    vmov.32 lr, d14[1]
    add r2, r2, lr
    str r2, [sp, #-40]
    b LoopRow

LoopRowEnd:
  sub sp, sp, #112
  vpop {q4-q7}
  pop {r0-r8, r10, r11, pc}
#endif
