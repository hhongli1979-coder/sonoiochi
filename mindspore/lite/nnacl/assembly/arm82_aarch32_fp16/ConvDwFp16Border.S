#ifdef ENABLE_ARM82_A321
#include "nnacl/assembly_global.h"

.text
.align 5
.global ConvDwFp16Border
#ifndef __APPLE__
.type ConvDwFp16Border, %function
#endif
// void ConvDwFp16Border(float16_t *dst, const float16_t *src, const float16_t *weight, const float16_t *bias,
//                       size_t height, size_t width, size_t in_kh_step, size_t in_kw_step, size_t kernel_w, size_t relu,
//                       size_t relu6)

// r0: dst, r1: src, r2: weight, r3: bias,
// #0: height, #4: width, #8: in_kh_step, #12: in_kw_step, #16: kernel_w, #20: relu, #24: relu6

asm_function ConvDwFp16Border
    // r13(sp) and r15(pc) can not be used!!
    // r4-r8 and q4-q7 must be saved according to https://static.docs.arm.com/ihi0042/i/aapcs32.pdf
    push {r3-r11, lr}
    vpush {q4-q7}
    add sp, sp, #104

    ldr r9, [sp]  // height
    ldr r6, [sp, #8]   // in_kh_step
    ldr r7, [sp, #12]  // in_kw_step
    ldr r8, [sp, #16]  // kernel_w
    mov r4, r1  // src_kh
    mov r5, r2  // weight_kh

    cmp r9, #0
    beq End
    cbnz r3, Bias
    Zero:
        veor q14, q14, q14
        b LoopHeight
    Bias:
        vld1.f16 {q14}, [r3]
    LoopHeight:
        mov r1, r4  // src_kw
        mov r2, r5  // weight_kw
        ldr r10, [sp, #4]  // width
        cmp r10, #6
        bge LoopWidth6
        cmp r10, #4
        bge LoopWidth4
        cmp r10, #1
        bge LoopWidth1
        b LoopWidthEnd
        LoopWidth6:
            veor q12, q12, q12
            veor q13, q13, q13
            vld1.16 {q0, q1}, [r2]!
            vld1.16 {q2, q3}, [r2]!
            vld1.16 {q4, q5}, [r2]!

            vld1.16 {q6}, [r1]
            add r1, r1, r7
            vld1.16 {q7}, [r1]
            add r1, r1, r7
            vld1.16 {q8}, [r1]
            add r1, r1, r7
            vld1.16 {q9}, [r1]
            add r1, r1, r7
            vld1.16 {q10}, [r1]
            add r1, r1, r7
            vld1.16 {q11}, [r1]
            add r1, r1, r7

            vmla.f16 q12, q0, q6
            vmla.f16 q13, q1, q7
            vmla.f16 q14, q2, q8
            vmla.f16 q12, q3, q9
            vmla.f16 q13, q4, q10
            vmla.f16 q14, q5, q11

            vadd.f16 q13, q13, q12
            vadd.f16 q14, q14, q13

            sub r10, #6
            cmp r10, #6
            bge LoopWidth6
            cmp r10, #4
            bge LoopWidth4
            cmp r10, #1
            bge LoopWidth1
            b LoopWidthEnd

        LoopWidth4:
            veor q12, q12, q12
            veor q13, q13, q13
            vld1.16 {q0, q1}, [r2]!
            vld1.16 {q2, q3}, [r2]!

            vld1.16 {q6}, [r1]
            add r1, r1, r7
            vld1.16 {q7}, [r1]
            add r1, r1, r7
            vld1.16 {q8}, [r1]
            add r1, r1, r7
            vld1.16 {q9}, [r1]
            add r1, r1, r7

            vmla.f16 q12, q0, q6
            vmla.f16 q13, q1, q7
            vmla.f16 q14, q2, q8
            vmla.f16 q12, q3, q9

            vadd.f16 q13, q13, q12
            vadd.f16 q14, q14, q13

            sub r10, #4
            cmp r10, #4
            bge LoopWidth4
            cmp r10, #1
            bge LoopWidth1
            b LoopWidthEnd

        LoopWidth1:
            vld1.16 {q0}, [r2]!
            vld1.16 {q6}, [r1]
            add r1, r1, r7
            vmla.f16 q14, q0, q6
            sub r10, #1
            cmp r10, #1
            bge LoopWidth1
            b LoopWidthEnd

        LoopWidthEnd:
            sub r9, r9, #1
            cmp r9, #0
            beq LoopHeightEnd
            add r4, r4, r6
            add r5, r5, r8
            b LoopHeight

    LoopHeightEnd:
        ldr r1, [sp, #20]
        ldr r2, [sp, #24]
        cbnz r2, Relu6
        cbnz r1, Relu
        b Write
        Relu6:
            vmov.i16 q0, #0x4600
            vmin.f16 q14, q14, q0
        Relu:
            veor q0, q0, q0
            vmax.f16 q14, q14, q0
        Write:
            vst1.16 {q14}, [r0]
End:
    sub sp, sp, #104
    vpop {q4-q7}
    pop {r3-r11, pc}
#endif
