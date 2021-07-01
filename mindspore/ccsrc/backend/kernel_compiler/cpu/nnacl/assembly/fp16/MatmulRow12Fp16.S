#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"

.text
.align 5

// void MatMulRow12xColFp16(const float16_t *a, const float16_t *b, float16_t *c, const float16_t *bias, int act_type,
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

asm_function MatMulRow12xColFp16
    sub sp, sp, #128
    st1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    st1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64

    ldr x8, [sp]
    add x8, x8, x8     // output_stride * sizeof(float16)
    cmp x7, #0
    ble LoopEnd
LoopRow12:
    cmp x7, #16  // col
    blt LoopCol8
    // 12 x 16
    LoopCol16:
        mov x11, x2  // cur_output
        mov x10, x0  // cur_input
        subs x13, x5, #1  // col
        ld1 {v0.4h, v1.4h, v2.4h}, [x10], #24                // cur_input
        ld1 {v4.8h, v5.8h}, [x1], #32                        // cur_weight
        fmul v8.8h, v4.8h, v0.h[0]
        fmul v9.8h, v5.8h, v0.h[0]
        fmul v10.8h, v4.8h, v0.h[1]
        fmul v11.8h, v5.8h, v0.h[1]
        fmul v12.8h, v4.8h, v0.h[2]
        fmul v13.8h, v5.8h, v0.h[2]
        fmul v14.8h, v4.8h, v0.h[3]
        fmul v15.8h, v5.8h, v0.h[3]
        fmul v16.8h, v4.8h, v1.h[0]
        fmul v17.8h, v5.8h, v1.h[0]
        fmul v18.8h, v4.8h, v1.h[1]
        fmul v19.8h, v5.8h, v1.h[1]
        fmul v20.8h, v4.8h, v1.h[2]
        fmul v21.8h, v5.8h, v1.h[2]
        fmul v22.8h, v4.8h, v1.h[3]
        fmul v23.8h, v5.8h, v1.h[3]
        fmul v24.8h, v4.8h, v2.h[0]
        fmul v25.8h, v5.8h, v2.h[0]
        fmul v26.8h, v4.8h, v2.h[1]
        fmul v27.8h, v5.8h, v2.h[1]
        fmul v28.8h, v4.8h, v2.h[2]
        fmul v29.8h, v5.8h, v2.h[2]
        fmul v30.8h, v4.8h, v2.h[3]
        fmul v31.8h, v5.8h, v2.h[3]

        beq Bias16
        cmp x13, #2
        blt LoopDepth16One

        LoopDepth16Tow:
            ld1 {v0.8h, v1.8h, v2.8h}, [x10], #48  // cur_input
            ld1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x1], #64         // cur_weight
            fmla v8.8h, v4.8h, v0.h[0]
            fmla v9.8h, v5.8h, v0.h[0]
            fmla v10.8h, v4.8h, v0.h[1]
            fmla v11.8h, v5.8h, v0.h[1]
            fmla v12.8h, v4.8h, v0.h[2]
            fmla v13.8h, v5.8h, v0.h[2]
            fmla v14.8h, v4.8h, v0.h[3]
            fmla v15.8h, v5.8h, v0.h[3]
            fmla v16.8h, v4.8h, v0.h[4]
            fmla v17.8h, v5.8h, v0.h[4]
            fmla v18.8h, v4.8h, v0.h[5]
            fmla v19.8h, v5.8h, v0.h[5]
            fmla v20.8h, v4.8h, v0.h[6]
            fmla v21.8h, v5.8h, v0.h[6]
            fmla v22.8h, v4.8h, v0.h[7]
            fmla v23.8h, v5.8h, v0.h[7]
            fmla v24.8h, v4.8h, v1.h[0]
            fmla v25.8h, v5.8h, v1.h[0]
            fmla v26.8h, v4.8h, v1.h[1]
            fmla v27.8h, v5.8h, v1.h[1]
            fmla v28.8h, v4.8h, v1.h[2]
            fmla v29.8h, v5.8h, v1.h[2]
            fmla v30.8h, v4.8h, v1.h[3]
            fmla v31.8h, v5.8h, v1.h[3]

            fmla v8.8h, v6.8h, v1.h[4]
            fmla v9.8h, v7.8h, v1.h[4]
            fmla v10.8h, v6.8h, v1.h[5]
            fmla v11.8h, v7.8h, v1.h[5]
            fmla v12.8h, v6.8h, v1.h[6]
            fmla v13.8h, v7.8h, v1.h[6]
            fmla v14.8h, v6.8h, v1.h[7]
            fmla v15.8h, v7.8h, v1.h[7]
            fmla v16.8h, v6.8h, v2.h[0]
            fmla v17.8h, v7.8h, v2.h[0]
            fmla v18.8h, v6.8h, v2.h[1]
            fmla v19.8h, v7.8h, v2.h[1]
            fmla v20.8h, v6.8h, v2.h[2]
            fmla v21.8h, v7.8h, v2.h[2]
            fmla v22.8h, v6.8h, v2.h[3]
            fmla v23.8h, v7.8h, v2.h[3]
            fmla v24.8h, v6.8h, v2.h[4]
            fmla v25.8h, v7.8h, v2.h[4]
            fmla v26.8h, v6.8h, v2.h[5]
            fmla v27.8h, v7.8h, v2.h[5]
            fmla v28.8h, v6.8h, v2.h[6]
            fmla v29.8h, v7.8h, v2.h[6]
            fmla v30.8h, v6.8h, v2.h[7]
            fmla v31.8h, v7.8h, v2.h[7]
            subs x13, x13, #2
            beq Bias16
            cmp x13, #2
            bge LoopDepth16Tow

        LoopDepth16One:
            ld1 {v0.4h, v1.4h, v2.4h}, [x10], #24  // cur_input
            ld1 {v3.8h, v4.8h}, [x1], #32         // cur_weight
            fmla v8.8h, v3.8h, v0.h[0]
            fmla v9.8h, v4.8h, v0.h[0]
            fmla v10.8h, v3.8h, v0.h[1]
            fmla v11.8h, v4.8h, v0.h[1]
            fmla v12.8h, v3.8h, v0.h[2]
            fmla v13.8h, v4.8h, v0.h[2]
            fmla v14.8h, v3.8h, v0.h[3]
            fmla v15.8h, v4.8h, v0.h[3]
            fmla v16.8h, v3.8h, v1.h[0]
            fmla v17.8h, v4.8h, v1.h[0]
            fmla v18.8h, v3.8h, v1.h[1]
            fmla v19.8h, v4.8h, v1.h[1]
            fmla v20.8h, v3.8h, v1.h[2]
            fmla v21.8h, v4.8h, v1.h[2]
            fmla v22.8h, v3.8h, v1.h[3]
            fmla v23.8h, v4.8h, v1.h[3]
            fmla v24.8h, v3.8h, v2.h[0]
            fmla v25.8h, v4.8h, v2.h[0]
            fmla v26.8h, v3.8h, v2.h[1]
            fmla v27.8h, v4.8h, v2.h[1]
            fmla v28.8h, v3.8h, v2.h[2]
            fmla v29.8h, v4.8h, v2.h[2]
            fmla v30.8h, v3.8h, v2.h[3]
            fmla v31.8h, v4.8h, v2.h[3]

        Bias16:
            cbz x3, Activation16
            ld1 {v0.8h, v1.8h}, [x3], #32
            fadd v8.8h, v8.8h, v0.8h
            fadd v9.8h, v9.8h, v1.8h
            fadd v10.8h, v10.8h, v0.8h
            fadd v11.8h, v11.8h, v1.8h
            fadd v12.8h, v12.8h, v0.8h
            fadd v13.8h, v13.8h, v1.8h
            fadd v14.8h, v14.8h, v0.8h
            fadd v15.8h, v15.8h, v1.8h
            fadd v16.8h, v16.8h, v0.8h
            fadd v17.8h, v17.8h, v1.8h
            fadd v18.8h, v18.8h, v0.8h
            fadd v19.8h, v19.8h, v1.8h
            fadd v20.8h, v20.8h, v0.8h
            fadd v21.8h, v21.8h, v1.8h
            fadd v22.8h, v22.8h, v0.8h
            fadd v23.8h, v23.8h, v1.8h
            fadd v24.8h, v24.8h, v0.8h
            fadd v25.8h, v25.8h, v1.8h
            fadd v26.8h, v26.8h, v0.8h
            fadd v27.8h, v27.8h, v1.8h
            fadd v28.8h, v28.8h, v0.8h
            fadd v29.8h, v29.8h, v1.8h
            fadd v30.8h, v30.8h, v0.8h
            fadd v31.8h, v31.8h, v1.8h

        Activation16:
            cmp x4, #3
            beq Relu616
            cmp x4, #1
            beq Relu16
            b Write16

        Relu616:
            movi v2.8h, #0x46, lsl #8
            fmin v8.8h, v8.8h, v2.8h
            fmin v9.8h, v9.8h, v2.8h
            fmin v10.8h, v10.8h, v2.8h
            fmin v11.8h, v11.8h, v2.8h
            fmin v12.8h, v12.8h, v2.8h
            fmin v13.8h, v13.8h, v2.8h
            fmin v14.8h, v14.8h, v2.8h
            fmin v15.8h, v15.8h, v2.8h
            fmin v16.8h, v16.8h, v2.8h
            fmin v17.8h, v17.8h, v2.8h
            fmin v18.8h, v18.8h, v2.8h
            fmin v19.8h, v19.8h, v2.8h
            fmin v20.8h, v20.8h, v2.8h
            fmin v21.8h, v21.8h, v2.8h
            fmin v22.8h, v22.8h, v2.8h
            fmin v23.8h, v23.8h, v2.8h
            fmin v24.8h, v24.8h, v2.8h
            fmin v25.8h, v25.8h, v2.8h
            fmin v26.8h, v26.8h, v2.8h
            fmin v27.8h, v27.8h, v2.8h
            fmin v28.8h, v28.8h, v2.8h
            fmin v29.8h, v29.8h, v2.8h
            fmin v30.8h, v30.8h, v2.8h
            fmin v31.8h, v31.8h, v2.8h

        Relu16:
            dup v2.8h, wzr
            fmax v8.8h, v8.8h, v2.8h
            fmax v9.8h, v9.8h, v2.8h
            fmax v10.8h, v10.8h, v2.8h
            fmax v11.8h, v11.8h, v2.8h
            fmax v12.8h, v12.8h, v2.8h
            fmax v13.8h, v13.8h, v2.8h
            fmax v14.8h, v14.8h, v2.8h
            fmax v15.8h, v15.8h, v2.8h
            fmax v16.8h, v16.8h, v2.8h
            fmax v17.8h, v17.8h, v2.8h
            fmax v18.8h, v18.8h, v2.8h
            fmax v19.8h, v19.8h, v2.8h
            fmax v20.8h, v20.8h, v2.8h
            fmax v21.8h, v21.8h, v2.8h
            fmax v22.8h, v22.8h, v2.8h
            fmax v23.8h, v23.8h, v2.8h
            fmax v24.8h, v24.8h, v2.8h
            fmax v25.8h, v25.8h, v2.8h
            fmax v26.8h, v26.8h, v2.8h
            fmax v27.8h, v27.8h, v2.8h
            fmax v28.8h, v28.8h, v2.8h
            fmax v29.8h, v29.8h, v2.8h
            fmax v30.8h, v30.8h, v2.8h
            fmax v31.8h, v31.8h, v2.8h

        Write16:
            st1 {v8.8h, v9.8h}, [x11], x8
            st1 {v10.8h, v11.8h}, [x11], x8
            st1 {v12.8h, v13.8h}, [x11], x8
            st1 {v14.8h, v15.8h}, [x11], x8
            st1 {v16.8h, v17.8h}, [x11], x8
            st1 {v18.8h, v19.8h}, [x11], x8
            st1 {v20.8h, v21.8h}, [x11], x8
            st1 {v22.8h, v23.8h}, [x11], x8
            st1 {v24.8h, v25.8h}, [x11], x8
            st1 {v26.8h, v27.8h}, [x11], x8
            st1 {v28.8h, v29.8h}, [x11], x8
            st1 {v30.8h, v31.8h}, [x11], x8
            add x2, x2, #32
            subs x7, x7, #16
            beq LoopEnd
            cmp x7, #16
            bge LoopCol16
    // 12 x 8
    LoopCol8:
        mov x11, x2 // cur_output
        mov x10, x0 // cur_input
        subs x13, x5, #1
        ld1 {v0.4h, v1.4h, v2.4h}, [x10], #24                // cur_input
        ld1 {v4.8h}, [x1], #16                              // cur_weight
        fmul v8.8h, v4.8h, v0.h[0]
        fmul v10.8h, v4.8h, v0.h[1]
        fmul v12.8h, v4.8h, v0.h[2]
        fmul v14.8h, v4.8h, v0.h[3]
        fmul v16.8h, v4.8h, v1.h[0]
        fmul v18.8h, v4.8h, v1.h[1]
        fmul v20.8h, v4.8h, v1.h[2]
        fmul v22.8h, v4.8h, v1.h[3]
        fmul v24.8h, v4.8h, v2.h[0]
        fmul v26.8h, v4.8h, v2.h[1]
        fmul v28.8h, v4.8h, v2.h[2]
        fmul v30.8h, v4.8h, v2.h[3]
        beq Bias8
        cmp x13, #2
        blt LoopDepth8One

        LoopDepth8Tow:
            ld1 {v0.8h, v1.8h, v2.8h}, [x10], #48  // cur_input
            ld1 {v4.8h, v5.8h}, [x1], #32         // cur_weight
            fmla v8.8h, v4.8h, v0.h[0]
            fmla v10.8h, v4.8h, v0.h[1]
            fmla v12.8h, v4.8h, v0.h[2]
            fmla v14.8h, v4.8h, v0.h[3]
            fmla v16.8h, v4.8h, v0.h[4]
            fmla v18.8h, v4.8h, v0.h[5]
            fmla v20.8h, v4.8h, v0.h[6]
            fmla v22.8h, v4.8h, v0.h[7]
            fmla v24.8h, v4.8h, v1.h[0]
            fmla v26.8h, v4.8h, v1.h[1]
            fmla v28.8h, v4.8h, v1.h[2]
            fmla v30.8h, v4.8h, v1.h[3]

            fmla v8.8h, v5.8h, v1.h[4]
            fmla v10.8h, v5.8h, v1.h[5]
            fmla v12.8h, v5.8h, v1.h[6]
            fmla v14.8h, v5.8h, v1.h[7]
            fmla v16.8h, v5.8h, v2.h[0]
            fmla v18.8h, v5.8h, v2.h[1]
            fmla v20.8h, v5.8h, v2.h[2]
            fmla v22.8h, v5.8h, v2.h[3]
            fmla v24.8h, v5.8h, v2.h[4]
            fmla v26.8h, v5.8h, v2.h[5]
            fmla v28.8h, v5.8h, v2.h[6]
            fmla v30.8h, v5.8h, v2.h[7]
            subs x13, x13, #2
            beq Bias8
            cmp x13, #2
            bge LoopDepth8Tow

        LoopDepth8One:
            ld1 {v0.4h, v1.4h, v2.4h}, [x10], #24  // cur_input
            ld1 {v3.8h}, [x1], #16               // cur_weight
            fmla v8.8h, v3.8h, v0.h[0]
            fmla v10.8h, v3.8h, v0.h[1]
            fmla v12.8h, v3.8h, v0.h[2]
            fmla v14.8h, v3.8h, v0.h[3]
            fmla v16.8h, v3.8h, v1.h[0]
            fmla v18.8h, v3.8h, v1.h[1]
            fmla v20.8h, v3.8h, v1.h[2]
            fmla v22.8h, v3.8h, v1.h[3]
            fmla v24.8h, v3.8h, v2.h[0]
            fmla v26.8h, v3.8h, v2.h[1]
            fmla v28.8h, v3.8h, v2.h[2]
            fmla v30.8h, v3.8h, v2.h[3]

        Bias8:
            cbz x3, Activation8
            ld1 {v0.8h}, [x3], #16
            fadd v8.8h, v8.8h, v0.8h
            fadd v10.8h, v10.8h, v0.8h
            fadd v12.8h, v12.8h, v0.8h
            fadd v14.8h, v14.8h, v0.8h
            fadd v16.8h, v16.8h, v0.8h
            fadd v18.8h, v18.8h, v0.8h
            fadd v20.8h, v20.8h, v0.8h
            fadd v22.8h, v22.8h, v0.8h
            fadd v24.8h, v24.8h, v0.8h
            fadd v26.8h, v26.8h, v0.8h
            fadd v28.8h, v28.8h, v0.8h
            fadd v30.8h, v30.8h, v0.8h

        Activation8:
            cmp x4, #3
            beq Relu68
            cmp x4, #1
            beq Relu8
            b Write8

        Relu68:
            movi v2.8h, #0x46, lsl #8
            fmin v8.8h, v8.8h, v2.8h
            fmin v10.8h, v10.8h, v2.8h
            fmin v12.8h, v12.8h, v2.8h
            fmin v14.8h, v14.8h, v2.8h
            fmin v16.8h, v16.8h, v2.8h
            fmin v18.8h, v18.8h, v2.8h
            fmin v20.8h, v20.8h, v2.8h
            fmin v22.8h, v22.8h, v2.8h
            fmin v24.8h, v24.8h, v2.8h
            fmin v26.8h, v26.8h, v2.8h
            fmin v28.8h, v28.8h, v2.8h
            fmin v30.8h, v30.8h, v2.8h

        Relu8:
            dup v2.8h, wzr
            fmax v8.8h, v8.8h, v2.8h
            fmax v10.8h, v10.8h, v2.8h
            fmax v12.8h, v12.8h, v2.8h
            fmax v14.8h, v14.8h, v2.8h
            fmax v16.8h, v16.8h, v2.8h
            fmax v18.8h, v18.8h, v2.8h
            fmax v20.8h, v20.8h, v2.8h
            fmax v22.8h, v22.8h, v2.8h
            fmax v24.8h, v24.8h, v2.8h
            fmax v26.8h, v26.8h, v2.8h
            fmax v28.8h, v28.8h, v2.8h
            fmax v30.8h, v30.8h, v2.8h

        Write8:
            st1 {v8.8h}, [x11], x8
            st1 {v10.8h}, [x11], x8
            st1 {v12.8h}, [x11], x8
            st1 {v14.8h}, [x11], x8
            st1 {v16.8h}, [x11], x8
            st1 {v18.8h}, [x11], x8
            st1 {v20.8h}, [x11], x8
            st1 {v22.8h}, [x11], x8
            st1 {v24.8h}, [x11], x8
            st1 {v26.8h}, [x11], x8
            st1 {v28.8h}, [x11], x8
            st1 {v30.8h}, [x11], x8

LoopEnd:
    sub sp, sp, #128
    ld1 {v8.8h, v9.8h, v10.8h, v11.8h}, [sp], #64
    ld1 {v12.8h, v13.8h, v14.8h, v15.8h}, [sp], #64
    ret
#endif
