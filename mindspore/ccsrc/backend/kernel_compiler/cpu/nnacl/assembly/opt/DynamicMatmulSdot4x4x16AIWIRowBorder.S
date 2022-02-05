#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"
.text
.align 5

// void DynamicMatmulSdot4x4x16AIWIRowBorder(const int8_t *a, const int8_t *b, float *out, size_t deep4,
//                                           float *multi_scales, float *bias, int row);
// x0: a(left matrix ptr)
// x1: b(right matrix ptr)
// x2: out ptr
// x3: deep4
// x4: multi_scales
// x5: bias
// w6: row

asm_function DynamicMatmulSdot4x4x16AIWIRowBorder
    dup v16.4s, wzr // dup:Duplicate general-purpose register to vector.
    dup v17.4s, wzr
    dup v18.4s, wzr
    dup v19.4s, wzr
    dup v20.4s, wzr
    dup v21.4s, wzr
    dup v22.4s, wzr
    dup v23.4s, wzr
    dup v24.4s, wzr
    dup v25.4s, wzr
    dup v26.4s, wzr
    dup v27.4s, wzr

    mov x18, x1 // reload rhs ptr
    mov x17, x0 // reload lhs ptr
    mov x16, x3 // reload depth

    LoopDepth:
        cmp w6, #3
        beq Row3
        cmp w6, #2
        beq Row2
        cmp w6, #1
        beq Row1
        Row3:
            ld1 {v0.16b}, [x17], #16
            ld1 {v1.16b, v2.16b, v3.16b, v4.16b}, [x18], #64

            sdot v16.4s, v1.16b, v0.4b[0]
            sdot v17.4s, v2.16b, v0.4b[0]
            sdot v18.4s, v3.16b, v0.4b[0]
            sdot v19.4s, v4.16b, v0.4b[0]
            sdot v20.4s, v1.16b, v0.4b[1]
            sdot v21.4s, v2.16b, v0.4b[1]
            sdot v22.4s, v3.16b, v0.4b[1]
            sdot v23.4s, v4.16b, v0.4b[1]
            sdot v24.4s, v1.16b, v0.4b[2]
            sdot v25.4s, v2.16b, v0.4b[2]
            sdot v26.4s, v3.16b, v0.4b[2]
            sdot v27.4s, v4.16b, v0.4b[2]
            b LoopDepthTail
        Row2:
            ld1 {v0.16b}, [x17], #16
            ld1 {v1.16b, v2.16b, v3.16b, v4.16b}, [x18], #64

            sdot v16.4s, v1.16b, v0.4b[0]
            sdot v17.4s, v2.16b, v0.4b[0]
            sdot v18.4s, v3.16b, v0.4b[0]
            sdot v19.4s, v4.16b, v0.4b[0]
            sdot v20.4s, v1.16b, v0.4b[1]
            sdot v21.4s, v2.16b, v0.4b[1]
            sdot v22.4s, v3.16b, v0.4b[1]
            sdot v23.4s, v4.16b, v0.4b[1]
            b LoopDepthTail
        Row1:
            ld1 {v0.16b}, [x17], #16
            ld1 {v1.16b, v2.16b, v3.16b, v4.16b}, [x18], #64

            sdot v16.4s, v1.16b, v0.4b[0]
            sdot v17.4s, v2.16b, v0.4b[0]
            sdot v18.4s, v3.16b, v0.4b[0]
            sdot v19.4s, v4.16b, v0.4b[0]
            b LoopDepthTail
    LoopDepthTail:
        subs x16, x16, #16
        bgt LoopDepth

Convert2Float:
    scvtf v16.4s, v16.4s
    scvtf v17.4s, v17.4s
    scvtf v18.4s, v18.4s
    scvtf v19.4s, v19.4s
    scvtf v20.4s, v20.4s
    scvtf v21.4s, v21.4s
    scvtf v22.4s, v22.4s
    scvtf v23.4s, v23.4s
    scvtf v24.4s, v24.4s
    scvtf v25.4s, v25.4s
    scvtf v26.4s, v26.4s
    scvtf v27.4s, v27.4s

MultiplyScale:
    // multi_scale * input_matrix
    ld1 {v1.4s, v2.4s, v3.4s, v4.4s}, [x4], #64

    fmul v16.4s,v16.4s,v1.4s
    fmul v17.4s,v17.4s,v2.4s
    fmul v18.4s,v18.4s,v3.4s
    fmul v19.4s,v19.4s,v4.4s

    fmul v20.4s,v20.4s,v1.4s
    fmul v21.4s,v21.4s,v2.4s
    fmul v22.4s,v22.4s,v3.4s
    fmul v23.4s,v23.4s,v4.4s

    fmul v24.4s,v24.4s,v1.4s
    fmul v25.4s,v25.4s,v2.4s
    fmul v26.4s,v26.4s,v3.4s
    fmul v27.4s,v27.4s,v4.4s

AddBias:
    // +bias
    cbz x5, StoreData
    ld1 {v1.4s, v2.4s, v3.4s, v4.4s}, [x5], #64

    fadd v16.4s,v16.4s,v1.4s
    fadd v17.4s,v17.4s,v2.4s
    fadd v18.4s,v18.4s,v3.4s
    fadd v19.4s,v19.4s,v4.4s

    fadd v20.4s,v20.4s,v1.4s
    fadd v21.4s,v21.4s,v2.4s
    fadd v22.4s,v22.4s,v3.4s
    fadd v23.4s,v23.4s,v4.4s

    fadd v24.4s,v24.4s,v1.4s
    fadd v25.4s,v25.4s,v2.4s
    fadd v26.4s,v26.4s,v3.4s
    fadd v27.4s,v27.4s,v4.4s

StoreData1:
    st1 {v16.4s,v17.4s,v18.4s,v19.4s}, [x2]
    ret
StoreData2:
    st1 {v16.4s,v17.4s,v18.4s,v19.4s}, [x2], x3
    st1 {v20.4s,v21.4s,v22.4s,v23.4s}, [x2]
    ret
StoreData3:
    st1 {v16.4s,v17.4s,v18.4s,v19.4s}, [x2], x3
    st1 {v20.4s,v21.4s,v22.4s,v23.4s}, [x2], x3
    st1 {v24.4s,v25.4s,v26.4s,v27.4s}, [x2]
    ret

StoreData:
    cmp w6, #3
    beq StoreData3
    cmp w6, #2
    beq StoreData2
    cmp w6, #1
    beq StoreData1
    ret
#endif
