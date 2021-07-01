#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"

.text
.align 5

// void MatMulRow1xColFp16(const float16_t *a, const float16_t *b, float16_t *c, const float16_t *bias, int act_type,
//                         int depth, int row, int col, size_t stride, size_t writeMode)
// x0: a
// x1: b
// x2: c
// x3: bias
// x4: act_type     : ActType_No, ActType_Relu, ActType_Sigmod, ActType_Relu6, ActType_Prelu
// x5: depth        : Ic
// x6: row          : remain_row
// x7: col
// x8: stride       : output_stride  x8 = x8 * 2

asm_function MatMulRow1xColFp16
    sub sp, sp, #128
    st1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    st1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64

    ldr x8, [sp]
    add x8, x8, x8     // output_stride * sizeof(float16)
    cmp x7, #0
    ble LoopEnd
LoopRow1:
    cmp x7, #16  // col
    blt LoopCol8
    // 1 x 16
    LoopCol16:
        mov x11, x2  // cur_output
        mov x10, x0  // cur_input
        mov x12, x5  // depth
        dup v12.4s, wzr
        dup v13.4s, wzr
        dup v14.4s, wzr
        dup v15.4s, wzr
        cmp x12, #8
        bge LoopDepth16x8
        cmp x12, #4
        bge LoopDepth16x4
        b LoopDepth16x1
        LoopDepth16x8:
            ld1 {v0.8h}, [x10], #16  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v4.8h, v0.h[0]
            fmla v13.8h, v5.8h, v0.h[0]
            fmla v14.8h, v6.8h, v0.h[1]
            fmla v15.8h, v7.8h, v0.h[1]

            ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v8.8h, v0.h[2]
            fmla v13.8h, v9.8h, v0.h[2]
            fmla v14.8h, v10.8h, v0.h[3]
            fmla v15.8h, v11.8h, v0.h[3]

            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v4.8h, v0.h[4]
            fmla v13.8h, v5.8h, v0.h[4]
            fmla v14.8h, v6.8h, v0.h[5]
            fmla v15.8h, v7.8h, v0.h[5]

            ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v8.8h, v0.h[6]
            fmla v13.8h, v9.8h, v0.h[6]
            fmla v14.8h, v10.8h, v0.h[7]
            fmla v15.8h, v11.8h, v0.h[7]

            subs x12, x12, #8
            beq Bias16
            cmp x12, #8
            bge LoopDepth16x8
            cmp x12, #4
            bge LoopDepth16x4
            b LoopDepth16x1

        LoopDepth16x4:
            ld1 {v0.4h}, [x10], #8  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v4.8h, v0.h[0]
            fmla v13.8h, v5.8h, v0.h[0]
            fmla v14.8h, v6.8h, v0.h[1]
            fmla v15.8h, v7.8h, v0.h[1]

            ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v8.8h, v0.h[2]
            fmla v13.8h, v9.8h, v0.h[2]
            fmla v14.8h, v10.8h, v0.h[3]
            fmla v15.8h, v11.8h, v0.h[3]

            subs x12, x12, #4
            beq Bias16
            cmp x12, #4
            bge LoopDepth16x4
            b LoopDepth16x1

        LoopDepth16x1:
            ld1 {v0.h}[0], [x10], #2  // cur_input
            ld1 {v4.8h, v5.8h}, [x1], #32         // cur_weight
            fmla v12.8h, v4.8h, v0.h[0]
            fmla v13.8h, v5.8h, v0.h[0]
            subs x12, x12, #1
            beq Bias16
            b LoopDepth16x1

        Bias16:
            fadd v12.8h, v12.8h, v14.8h
            fadd v13.8h, v13.8h, v15.8h
            cbz x3, Activation16
            ld1 {v0.8h, v1.8h}, [x3], #32
            fadd v12.8h, v12.8h, v0.8h
            fadd v13.8h, v13.8h, v1.8h

        Activation16:
            cmp x4, #3
            beq Relu616
            cmp x4, #1
            beq Relu16
            b Write16

        Relu616:
            movi v2.8h, #0x46, lsl #8
            fmin v12.8h, v12.8h, v2.8h
            fmin v13.8h, v13.8h, v2.8h

        Relu16:
            dup v2.8h, wzr
            fmax v12.8h, v12.8h, v2.8h
            fmax v13.8h, v13.8h, v2.8h

        Write16:
            st1 {v12.8h, v13.8h}, [x11], x8
            add x2, x2, #32
            subs x7, x7, #16
            beq LoopEnd
            cmp x7, #16
            bge LoopCol16
    // 1 x 8
    LoopCol8:
        mov x11, x2  // cur_output
        mov x10, x0  // cur_input
        mov x12, x5  // depth
        dup v12.4s, wzr
        dup v13.4s, wzr
        dup v14.4s, wzr
        cmp x12, #8
        bge LoopDepth8x8
        cmp x12, #4
        bge LoopDepth8x4
        b LoopDepth8x1
        LoopDepth8x8:
            ld1 {v0.8h}, [x10], #16  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v4.8h, v0.h[0]
            fmla v13.8h, v5.8h, v0.h[1]
            fmla v14.8h, v6.8h, v0.h[2]
            fmla v12.8h, v7.8h, v0.h[3]

            ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [x1], #64         // cur_weight
            fmla v13.8h, v8.8h, v0.h[4]
            fmla v14.8h, v9.8h, v0.h[5]
            fmla v12.8h, v10.8h, v0.h[6]
            fmla v13.8h, v11.8h, v0.h[7]

            subs x12, x12, #8
            beq Bias8
            cmp x12, #8
            bge LoopDepth8x8
            cmp x12, #4
            bge LoopDepth8x4
            b LoopDepth8x1
        LoopDepth8x4:
            ld1 {v0.4h}, [x10], #8  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            fmla v12.8h, v4.8h, v0.h[0]
            fmla v13.8h, v5.8h, v0.h[1]
            fmla v14.8h, v6.8h, v0.h[2]
            fmla v12.8h, v7.8h, v0.h[3]

            subs x12, x12, #4
            beq Bias8
            cmp x12, #4
            bge LoopDepth8x4
            b LoopDepth8x1

        LoopDepth8x1:
            ld1 {v0.h}[0], [x10], #2  // cur_input
            ld1 {v4.8h}, [x1], #16         // cur_weight
            fmla v12.8h, v4.8h, v0.h[0]
            subs x12, x12, #1
            beq Bias8
            b LoopDepth8x1
        Bias8:
            fadd v12.8h, v12.8h, v13.8h
            fadd v12.8h, v12.8h, v14.8h
            cbz x3, Activation8
            ld1 {v0.8h}, [x3], #16
            fadd v12.8h, v12.8h, v0.8h

        Activation8:
            cmp x4, #3
            beq Relu68
            cmp x4, #1
            beq Relu8
            b Write8

        Relu68:
            movi v2.8h, #0x46, lsl #8
            fmin v12.8h, v12.8h, v2.8h

        Relu8:
            dup v2.8h, wzr
            fmax v12.8h, v12.8h, v2.8h

        Write8:
            st1 {v12.8h}, [x11], x8

LoopEnd:
    sub sp, sp, #128
    ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    ld1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64
    ret
#endif
