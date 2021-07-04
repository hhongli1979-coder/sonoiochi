#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"

.text
.align 5

// void MatMul8x8Fp16(const float16_t *a, const float16_t *b, float16_t *c, const float16_t *bias, int act_type,
//                          int depth, int row, int col, size_t stride)
// x0: a
// x1: b
// x2: c
// x3: bias
// x4: act_type     : ActType_No, ActType_Relu, ActType_Sigmod, ActType_Relu6, ActType_Prelu
// x5: depth        : Ic
// x6: row          : remain_row
// x7: col
// x8: stride       : output_stride  x8 = x8 * 2

asm_function MatMul8xColFp16
    sub sp, sp, #128
    st1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    st1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64

    ldr x8, [sp]
    add x8, x8, x8  // output_stride * sizeof(float16)
    cmp x7, #0
    ble LoopEnd

.macro LOAD_BIAS_LOOP_8 addr
    ld1 {v8.8h}, [\addr], #16
    mov v9.8h, v8.8h
    mov v10.8h, v8.8h
    mov v11.8h, v8.8h
    mov v12.8h, v8.8h
    mov v13.8h, v8.8h
    mov v14.8h, v8.8h
    mov v15.8h, v8.8h
.endm

.macro FMLA_LOOP_8 x y
    fmla v8.8h, \x, \y[0]
    fmla v9.8h, \x, \y[1]
    fmla v10.8h, \x, \y[2]
    fmla v11.8h, \x, \y[3]
    fmla v12.8h, \x, \y[4]
    fmla v13.8h, \x, \y[5]
    fmla v14.8h, \x, \y[6]
    fmla v15.8h, \x, \y[7]
.endm

dup v30.8h, wzr  // relu
movi v31.8h, #0x46, lsl #8  // rely6

LoopRow8:
    LoopCol8:
        mov x11, x2  // cur_output
        mov x10, x0  // cur_input
        mov x12, x5  // depth
        LOAD_BIAS_LOOP_8 x3
        cmp x12, #8
        blt LoopDepth8x1
        LoopDepth8x8:
            ld1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x10], #64  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            FMLA_LOOP_8 v4.8h, v0.h
            FMLA_LOOP_8 v5.8h, v1.h
            FMLA_LOOP_8 v6.8h, v2.h
            FMLA_LOOP_8 v7.8h, v3.h
            ld1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x10], #64  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            FMLA_LOOP_8 v4.8h, v0.h
            FMLA_LOOP_8 v5.8h, v1.h
            FMLA_LOOP_8 v6.8h, v2.h
            FMLA_LOOP_8 v7.8h, v3.h
            subs x12, x12, #8
            beq Activation8
            cmp x12, #8
            bge LoopDepth8x8

        LoopDepth8x1:
            ld1 {v0.8h}, [x10], #16  // cur_input
            ld1 {v4.8h}, [x1], #16         // cur_weight
            FMLA_LOOP_8 v4.8h, v0.h
            subs x12, x12, #1
            bgt LoopDepth8x1

        Activation8:
            cmp x4, #3
            beq Relu68
            cmp x4, #1
            beq Relu8
            b Write8

        Relu68:
            fmin v8.8h, v8.8h, v31.8h
            fmin v9.8h, v9.8h, v31.8h
            fmin v10.8h, v10.8h, v31.8h
            fmin v11.8h, v11.8h, v31.8h
            fmin v12.8h, v12.8h, v31.8h
            fmin v13.8h, v13.8h, v31.8h
            fmin v14.8h, v14.8h, v31.8h
            fmin v15.8h, v15.8h, v31.8h

        Relu8:
            fmax v8.8h, v8.8h, v30.8h
            fmax v9.8h, v9.8h, v30.8h
            fmax v10.8h, v10.8h, v30.8h
            fmax v11.8h, v11.8h, v30.8h
            fmax v12.8h, v12.8h, v30.8h
            fmax v13.8h, v13.8h, v30.8h
            fmax v14.8h, v14.8h, v30.8h
            fmax v15.8h, v15.8h, v30.8h

        Write8:
            st1 {v8.8h}, [x11], x8
            st1 {v9.8h}, [x11], x8
            st1 {v10.8h}, [x11], x8
            st1 {v11.8h}, [x11], x8
            st1 {v12.8h}, [x11], x8
            st1 {v13.8h}, [x11], x8
            st1 {v14.8h}, [x11], x8
            st1 {v15.8h}, [x11], x8
            add x2, x2, #16
            subs x7, x7, #8
            ble LoopEnd
            b LoopCol8

LoopEnd:
    sub sp, sp, #128
    ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    ld1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64
    ret
#endif
