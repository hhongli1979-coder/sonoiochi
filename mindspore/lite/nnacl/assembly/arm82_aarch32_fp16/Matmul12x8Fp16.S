#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"
    .text
    .align 5
    .global MatMul12x8Fp16
#ifndef __APPLE__
    .type MatMul12x8Fp16, %function
#endif

// void MatMul12x8Fp16(const float16_t *a, const float16_t *b, float16_t *dst, const float16_t *bias, ActType act_type,
//                     int deep, int row, int col, int stride, bool write_mode);
// r0: a
// r1: b
// r2: dst
// r3: bias
// r4: act_type
// r5: depth
// r6: row
// r7: col
// r8: stride
// lr: writeNhwc/writeWino

asm_function MatMul12x8Fp16
    // r4-r8 and q4-q7 must be saved according to https://static.docs.arm.com/ihi0042/i/aapcs32.pdf
    push {r0-r8, r10, r11, lr}
    add sp, sp, #48

    ldr r5, [sp, #4]
    ldr r6, [sp, #8]
    ldr r7, [sp, #12]
    ldr r8, [sp, #16]

    mov r1, r10  // b
    mov r5, r9  // depth
    mov r7, r11  // col
a       .req    r0
b       .req    r1
dst     .req    r2
bias    .rep    r3
act     .rep    r4
depth   .req    r5
col     .req    r7
stride  .rep    r8

.macro STORE_C8 p1, p2
    vst1.16 {\p1}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C7 p1, p2, p3, p4
    vst1.16 {\p1}, [dst]
    vst1.32 {\p2}, [dst]
    vst1.16 {\p3}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C6 p1, p2, p3
    vst1.16 {\p1}, [dst]
    vst1.32 {\p2}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C5 p1, p2, p3
    vst1.16 {\p1}, [dst]
    vst1.16 {\p2}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C4 p1, p2
    vst1.16 {\p1}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C3 p1, p2, p3
    vst1.32 {\p1}, [dst]
    vst1.16 {\p2}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C2 p1, p2
    vst1.32 {\p1}, [dst]
    add dst, dst, stride
.endm

.macro STORE_C1 p1, p2
    vst1.16 {\p1}, [dst]
    add dst, dst, stride
.endm

cmp row, #12
ge LoopRow12
cmo row, #8
ge LoopRow8
b LoopRow4

LoopRow12:
    mov r10, b
    mov r11, col
    LooopCol8:
        mov r9, depth
        veor q4, q4, q4
        veor q5, q4, q5
        veor q6, q6, q6
        veor q7, q7, q7
        veor q8, q8, q8
        veor q9, q9, q9
        veor q10, q10, q10
        veor q11, q11, q11
        veor q12, q12, q12
        veor q13, q13, q13
        veor q14, q14, q14
        veor q15, q15, q15
        LoopDepth_12:
            vld1.16 {q0, d2}, [a]!
            vld1.16 {q2}, [b]!
            vmla.f16 q4, q2, d0[0]
            vmla.f16 q5, q2, d0[1]
            vmla.f16 q6, q2, d0[2]
            vmla.f16 q7, q2, d0[3]
            vmla.f16 q8, q2, d1[0]
            vmla.f16 q9, q2, d1[1]
            vmla.f16 q10, q2, d1[2]
            vmla.f16 q11, q2, d1[3]
            vmla.f16 q12, q2, d2[0]
            vmla.f16 q13, q2, d2[1]
            vmla.f16 q14, q2, d2[2]
            vmla.f16 q15, q2, d2[3]
            
            subs depth, depth, #1
            bne LoopDepth_12
        
        Bias_12:
            cmp bias, #0
            beq Activation
            vld1.16 {q0}, [bias]!
            vld1.16 {q0}, [bias]!
            vadd.f16 q4, q4, q0
            vadd.f16 q5, q5, q0
            vadd.f16 q6, q6, q0
            vadd.f16 q7, q7, q0
            vadd.f16 q8, q8, q0
            vadd.f16 q9, q9, q0
            vadd.f16 q10, q10, q0
            vadd.f16 q11, q11, q0
            vadd.f16 q12, q12, q0
            vadd.f16 q13, q13, q0
            vadd.f16 q14, q14, q0
            vadd.f16 q15, q15, q0
        
        Activation_12:
            cmp act, #3
            beq Relu6_12
            cmp act, #1
            beq Relu_12
            b Write

        Relu6_12:
            vmov.i32 q2, #6
            vcvt.f16.s32 q2, q2
            vadd.f16 q4, q4, q2
            vadd.f16 q5, q5, q2
            vadd.f16 q6, q6, q2
            vadd.f16 q7, q7, q2
            vmin.f16 q8, q8, q2
            vmin.f16 q9, q9, q2
            vmin.f16 q10, q10, q2
            vmin.f16 q11, q11, q2
            vmin.f16 q12, q12, q2
            vmin.f16 q13, q13, q2
            vmin.f16 q14, q14, q2
            vmin.f16 q15, q15, q2

        Relu_12:
            veor q3, q3, q3
            vmax.f16 q4, q4, q3
            vmax.f16 q5, q5, q3
            vmax.f16 q6, q6, q3
            vmax.f16 q7, q7, q3
            vmax.f16 q8, q8, q3
            vmax.f16 q9, q9, q3
            vmax.f16 q10, q10, q3
            vmax.f16 q11, q11, q3
            vmax.f16 q12, q12, q3
            vmax.f16 q13, q13, q3
            vmax.f16 q14, q14, q3
            vmax.f16 q15, q15, q3

        Write12xC:
            cmp col, #8
            beq Write12x8
            cmp col, #1
            beq Write12x1
            cmp col, #2
            beq Write12x2
            cmp col, #3
            beq Write12x3
            cmp col, #4
            beq Write12x4
            cmp col, #5
            beq Write12x5
            cmp col, #6
            beq Write12x6
            b Write12x7
        
        Write12x8:
            STORE_C8 q4
            STORE_C8 q5
            STORE_C8 q6
            STORE_C8 q7
            STORE_C8 q8
            STORE_C8 q9
            STORE_C8 q10
            STORE_C8 q11
            STORE_C8 q12
            STORE_C8 q13
            STORE_C8 q14
            STORE_C8 q15
            b WriteEnd
        Write12x1:
            STORE_C1 q4
            STORE_C1 q5
            STORE_C1 q6
            STORE_C1 q7
            STORE_C1 q8
            STORE_C1 q9
            STORE_C1 q10
            STORE_C1 q11
            STORE_C1 q12
            STORE_C1 q13
            STORE_C1 q14
            STORE_C1 q15
            b WriteEnd
        Write12x2:
            STORE_C2 q4
            STORE_C2 q5
            STORE_C2 q6
            STORE_C2 q7
            STORE_C2 q8
            STORE_C2 q9
            STORE_C2 q10
            STORE_C2 q11
            STORE_C2 q12
            STORE_C2 q13
            STORE_C2 q14
            STORE_C2 q15
            b WriteEnd
        Write12x3:
            STORE_C3 d8, d9[0]
            STORE_C3 d10, d11[0]
            STORE_C3 d12, d13[0]
            STORE_C3 d14, d15[0]
            STORE_C3 d16, d17[0]
            STORE_C3 d18, d19[0]
            STORE_C3 d20, d21[0]
            STORE_C3 d22, d23[0]
            STORE_C3 d24, d25[0]
            STORE_C3 d26, d27[0]
            STORE_C3 d28, d29[0]
            STORE_C3 d30, d31[0]
            b WriteEnd
        Write12x4:
            STORE_C4 d8
            STORE_C4 d10
            STORE_C4 d12
            STORE_C4 d14
            STORE_C4 d16
            STORE_C4 d18
            STORE_C4 d20
            STORE_C4 d22
            STORE_C4 d24
            STORE_C4 d26
            STORE_C4 d28
            STORE_C4 d30
            b WriteEnd
        Write12x5:
            STORE_C5 d8, d9[0]
            STORE_C5 d10, d11[0]
            STORE_C5 d12, d13[0]
            STORE_C5 d14, d15[0]
            STORE_C5 d16, d17[0]
            STORE_C5 d18, d19[0]
            STORE_C5 d20, d21[0]
            STORE_C5 d22, d23[0]
            STORE_C5 d24, d25[0]
            STORE_C5 d26, d27[0]
            STORE_C5 d28, d29[0]
            STORE_C5 d30, d31[0]
            b WriteEnd
        Write12x6:
            STORE_C6 d8, d9[0]
            STORE_C6 d10, d11[0]
            STORE_C6 d12, d13[0]
            STORE_C6 d14, d15[0]
            STORE_C6 d16, d17[0]
            STORE_C6 d18, d19[0]
            STORE_C6 d20, d21[0]
            STORE_C6 d22, d23[0]
            STORE_C6 d24, d25[0]
            STORE_C6 d26, d27[0]
            STORE_C6 d28, d29[0]
            STORE_C6 d30, d31[0]
            b WriteEnd
        Write12x7:
            STORE_C7 d8, d9[0], d9[2]
            STORE_C7 d10, d11[0], d11[2]
            STORE_C7 d12, d13[0], d13[2]
            STORE_C7 d14, d15[0], d15[2]
            STORE_C7 d16, d17[0], d17[2]
            STORE_C7 d18, d19[0], d19[2]
            STORE_C7 d20, d21[0], d21[2]
            STORE_C7 d22, d23[0], d23[2]
            STORE_C7 d24, d25[0], d25[2]
            STORE_C7 d26, d27[0], d27[2]
            STORE_C7 d28, d29[0], d29[2]
            STORE_C7 d30, d31[0], d31[2]
            b WriteEnd

LoopRow8:
    mov r10, b
    mov r11, col
    LooopCol8:
        mov r9, depth
        veor q4, q4, q4
        veor q5, q4, q5
        veor q6, q6, q6
        veor q7, q7, q7
        veor q8, q8, q8
        veor q9, q9, q9
        veor q10, q10, q10
        veor q11, q11, q11
        LoopDepth_8:
            vld1.16 {q0, d2}, [a]!
            vld1.16 {q2}, [b]!
            vmla.f16 q4, q2, d0[0]
            vmla.f16 q5, q2, d0[1]
            vmla.f16 q6, q2, d0[2]
            vmla.f16 q7, q2, d0[3]
            vmla.f16 q8, q2, d1[0]
            vmla.f16 q9, q2, d1[1]
            vmla.f16 q10, q2, d1[2]
            vmla.f16 q11, q2, d1[3]

            subs depth, depth, #1
            bne LoopDepth_8

        Bias_8:
            cmp bias, #0
            beq Activation_8
            vld1.16 {q0}, [bias]!
            vld1.16 {q0}, [bias]!
            vadd.f16 q4, q4, q0
            vadd.f16 q5, q5, q0
            vadd.f16 q6, q6, q0
            vadd.f16 q7, q7, q0
            vadd.f16 q8, q8, q0
            vadd.f16 q9, q9, q0
            vadd.f16 q10, q10, q0
            vadd.f16 q11, q11, q0

        Activation_8:
            cmp act, #3
            beq Relu6_8
            cmp act, #1
            beq Relu_8
            b Write

        Relu6_8:
            vmov.i32 q2, #6
            vcvt.f16.s32 q2, q2
            vadd.f16 q4, q4, q2
            vadd.f16 q5, q5, q2
            vadd.f16 q6, q6, q2
            vadd.f16 q7, q7, q2
            vmin.f16 q8, q8, q2
            vmin.f16 q9, q9, q2
            vmin.f16 q10, q10, q2
            vmin.f16 q11, q11, q2

        Relu_8:
            veor q3, q3, q3
            vmax.f16 q4, q4, q3
            vmax.f16 q5, q5, q3
            vmax.f16 q6, q6, q3
            vmax.f16 q7, q7, q3
            vmax.f16 q8, q8, q3
            vmax.f16 q9, q9, q3
            vmax.f16 q10, q10, q3
            vmax.f16 q11, q11, q3

        Write8xC:
            cmp col, #8
            beq Write8x8
            cmp col, #1
            beq Write8x1
            cmp col, #2
            beq Write8x2
            cmp col, #3
            beq Write8x3
            cmp col, #4
            beq Write8x4
            cmp col, #5
            beq Write8x5
            cmp col, #6
            beq Write8x6
            b Write8x7

        Write8x8:
            STORE_C8 q4
            STORE_C8 q5
            STORE_C8 q6
            STORE_C8 q7
            STORE_C8 q8
            STORE_C8 q9
            STORE_C8 q10
            STORE_C8 q11
            b WriteEnd
        Write8x1:
            STORE_C1 q4
            STORE_C1 q5
            STORE_C1 q6
            STORE_C1 q7
            STORE_C1 q8
            STORE_C1 q9
            STORE_C1 q10
            STORE_C1 q11
            b WriteEnd
        Write8x2:
            STORE_C2 q4
            STORE_C2 q5
            STORE_C2 q6
            STORE_C2 q7
            STORE_C2 q8
            STORE_C2 q9
            STORE_C2 q10
            STORE_C2 q11
            b WriteEnd
        Write8x3:
            STORE_C3 d8, d9[0]
            STORE_C3 d10, d11[0]
            STORE_C3 d12, d13[0]
            STORE_C3 d14, d15[0]
            STORE_C3 d16, d17[0]
            STORE_C3 d18, d19[0]
            STORE_C3 d20, d21[0]
            STORE_C3 d22, d23[0]
            b WriteEnd
        Write8x4:
            STORE_C4 d8
            STORE_C4 d10
            STORE_C4 d12
            STORE_C4 d14
            STORE_C4 d16
            STORE_C4 d18
            STORE_C4 d20
            STORE_C4 d22
            b WriteEnd
        Write8x5:
            STORE_C5 d8, d9[0]
            STORE_C5 d10, d11[0]
            STORE_C5 d12, d13[0]
            STORE_C5 d14, d15[0]
            STORE_C5 d16, d17[0]
            STORE_C5 d18, d19[0]
            STORE_C5 d20, d21[0]
            STORE_C5 d22, d23[0]
            b WriteEnd
        Write8x6:
            STORE_C6 d8, d9[0]
            STORE_C6 d10, d11[0]
            STORE_C6 d12, d13[0]
            STORE_C6 d14, d15[0]
            STORE_C6 d16, d17[0]
            STORE_C6 d18, d19[0]
            STORE_C6 d20, d21[0]
            STORE_C6 d22, d23[0]
            b WriteEnd
        Write8x7:
            STORE_C7 d8, d9[0], d9[2]
            STORE_C7 d10, d11[0], d11[2]
            STORE_C7 d12, d13[0], d13[2]
            STORE_C7 d14, d15[0], d15[2]
            STORE_C7 d16, d17[0], d17[2]
            STORE_C7 d18, d19[0], d19[2]
            STORE_C7 d20, d21[0], d21[2]
            STORE_C7 d22, d23[0], d23[2]
            b WriteEnd


LoopRowEnd:
    sub sp, sp, #48
    pop {r0-stride, r10, r11, pc}
#endif
