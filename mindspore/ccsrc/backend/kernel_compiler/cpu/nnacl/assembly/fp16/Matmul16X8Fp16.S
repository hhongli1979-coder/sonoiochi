#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"

.text
.align 5

// void MatMul16x8Fp16(const float16_t *a, const float16_t *b, float16_t *c, const float16_t *bias, int act_type,
//                      int depth, int row, int col, size_t stride, size_t writeMode)
// x0: a
// x1: b
// x2: c
// x3: bias
// x4: act_type     : ActType_No, ActType_Relu, ActType_Sigmod, ActType_Relu6, ActType_Prelu
// x5: depth        : Ic
// x6: row          : remain_row
// x7: col
// x8: stride       : output_stride  x8 = x8 * 2

asm_function MatMul16xColFp16
    sub sp, sp, #128
    st1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    st1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64
    ldr x8, [sp]
    add x8, x8, x8  // output_stride * sizeof(float16)
    cmp x7, #0
    ble LoopEnd

.macro LOAD_BIAS_LOOP_16 addr
    ld1 {v8.8h}, [\addr], #16
    mov v9.8h, v8.8h
    mov v10.8h, v8.8h
    mov v11.8h, v8.8h
    mov v12.8h, v8.8h
    mov v13.8h, v8.8h
    mov v14.8h, v8.8h
    mov v15.8h, v8.8h
    mov v16.8h, v8.8h
    mov v17.8h, v8.8h
    mov v18.8h, v8.8h
    mov v19.8h, v8.8h
    mov v20.8h, v8.8h
    mov v21.8h, v8.8h
    mov v22.8h, v8.8h
    mov v23.8h, v8.8h
.endm

.macro FMLA_LOOP_16 x y z
    fmla v8.8h, \x, \y[0]
    fmla v9.8h, \x, \y[1]
    fmla v10.8h, \x, \y[2]
    fmla v11.8h, \x, \y[3]
    fmla v12.8h, \x, \y[4]
    fmla v13.8h, \x, \y[5]
    fmla v14.8h, \x, \y[6]
    fmla v15.8h, \x, \y[7]
    fmla v16.8h, \x, \z[0]
    fmla v17.8h, \x, \z[1]
    fmla v18.8h, \x, \z[2]
    fmla v19.8h, \x, \z[3]
    fmla v20.8h, \x, \z[4]
    fmla v21.8h, \x, \z[5]
    fmla v22.8h, \x, \z[6]
    fmla v23.8h, \x, \z[7]
.endm

dup v30.8h, wzr  // relu
movi v31.8h, #0x46, lsl #8  // rely6

LoopRow16:
    LoopCol16x8:
        mov x11, x2  // cur_output
        mov x10, x0  // cur_input
        mov x12, x5  // depth
        LOAD_BIAS_LOOP_16 x3
        cmp x12, #8
        blt LoopDepth16One

        LoopDepth16:
            ld1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x10], #64  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            FMLA_LOOP_16 v4.8h, v0.h, v1.h
            FMLA_LOOP_16 v5.8h, v2.h, v3.h
            ld1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x10], #64  // cur_input
            FMLA_LOOP_16 v6.8h, v0.h, v1.h
            FMLA_LOOP_16 v7.8h, v2.h, v3.h
            ld1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x10], #64  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            FMLA_LOOP_16 v4.8h, v0.h, v1.h
            FMLA_LOOP_16 v5.8h, v2.h, v3.h
            ld1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x10], #64  // cur_input
            FMLA_LOOP_16 v6.8h, v0.h, v1.h
            FMLA_LOOP_16 v7.8h, v2.h, v3.h
            subs x12, x12, #8
            beq Activation16
            cmp x12, #8
            bge LoopDepth16

        LoopDepth16One:
            ld1 {v0.8h, v1.8h}, [x10], #32  // cur_input
            ld1 {v4.8h}, [x1], #16         // cur_weight
            FMLA_LOOP_16 v4.8h, v0.h, v1.h
            subs x12, x12, #1
            bgt LoopDepth16One

        Activation16:
            cmp x4, #3
            beq Relu616
            cmp x4, #1
            beq Relu16
            b Write16

        Relu616:
            fmin v8.8h, v8.8h, v31.8h
            fmin v9.8h, v9.8h, v31.8h
            fmin v10.8h, v10.8h, v31.8h
            fmin v11.8h, v11.8h, v31.8h
            fmin v12.8h, v12.8h, v31.8h
            fmin v13.8h, v13.8h, v31.8h
            fmin v14.8h, v14.8h, v31.8h
            fmin v15.8h, v15.8h, v31.8h
            fmin v16.8h, v16.8h, v31.8h
            fmin v17.8h, v17.8h, v31.8h
            fmin v18.8h, v18.8h, v31.8h
            fmin v19.8h, v19.8h, v31.8h
            fmin v20.8h, v20.8h, v31.8h
            fmin v21.8h, v21.8h, v31.8h
            fmin v22.8h, v22.8h, v31.8h
            fmin v23.8h, v23.8h, v31.8h

        Relu16:
            fmax v8.8h, v8.8h, v30.8h
            fmax v9.8h, v9.8h, v30.8h
            fmax v10.8h, v10.8h, v30.8h
            fmax v11.8h, v11.8h, v30.8h
            fmax v12.8h, v12.8h, v30.8h
            fmax v13.8h, v13.8h, v30.8h
            fmax v14.8h, v14.8h, v30.8h
            fmax v15.8h, v15.8h, v30.8h
            fmax v16.8h, v16.8h, v30.8h
            fmax v17.8h, v17.8h, v30.8h
            fmax v18.8h, v18.8h, v30.8h
            fmax v19.8h, v19.8h, v30.8h
            fmax v20.8h, v20.8h, v30.8h
            fmax v21.8h, v21.8h, v30.8h
            fmax v22.8h, v22.8h, v30.8h
            fmax v23.8h, v23.8h, v30.8h

        Write16:
            add x2, x2, #16
            st1 {v8.8h}, [x11], x8
            st1 {v9.8h}, [x11], x8
            st1 {v10.8h}, [x11], x8
            st1 {v11.8h}, [x11], x8
            st1 {v12.8h}, [x11], x8
            st1 {v13.8h}, [x11], x8
            st1 {v14.8h}, [x11], x8
            st1 {v15.8h}, [x11], x8
            st1 {v16.8h}, [x11], x8
            st1 {v17.8h}, [x11], x8
            st1 {v18.8h}, [x11], x8
            st1 {v19.8h}, [x11], x8
            st1 {v20.8h}, [x11], x8
            st1 {v21.8h}, [x11], x8
            st1 {v22.8h}, [x11], x8
            st1 {v23.8h}, [x11], x8
            subs x7, x7, #8
            ble LoopEnd
            b LoopCol16x8

LoopEnd:
    sub sp, sp, #128
    ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    ld1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64
    ret
#endif
