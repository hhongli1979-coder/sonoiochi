#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"
.text
.align 5

// void DynamicMatmulSdot4x4x16AIWI(const int8_t *a, const int8_t *b, float *out, size_t deep4, float *multi_scales,
//                                  float *bias);
// x0: a(left matrix ptr)
// x1: b(right matrix ptr)
// x2: out ptr
// x3: deep4
// x4: multi_scales
// x5: bias

asm_function DynamicMatmulSdot4x4x16AIWI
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
    dup v28.4s, wzr
    dup v29.4s, wzr
    dup v30.4s, wzr
    dup v31.4s, wzr

    mov x18, x1 // reload rhs ptr
    mov x17, x0 // reload lhs ptr
    mov x16, x3 // reload depth

    LoopDepth:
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
        sdot v28.4s, v1.16b, v0.4b[3]
        sdot v29.4s, v2.16b, v0.4b[3]
        sdot v30.4s, v3.16b, v0.4b[3]
        sdot v31.4s, v4.16b, v0.4b[3]

        subs x16, x16, #16
        bgt LoopDepth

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
    scvtf v28.4s, v28.4s
    scvtf v29.4s, v29.4s
    scvtf v30.4s, v30.4s
    scvtf v31.4s, v31.4s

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

    fmul v28.4s,v28.4s,v1.4s
    fmul v29.4s,v29.4s,v2.4s
    fmul v30.4s,v30.4s,v3.4s
    fmul v31.4s,v31.4s,v4.4s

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

    fadd v28.4s,v28.4s,v1.4s
    fadd v29.4s,v29.4s,v2.4s
    fadd v30.4s,v30.4s,v3.4s
    fadd v31.4s,v31.4s,v4.4s

StoreData:
    st1 {v16.4s,v17.4s,v18.4s,v19.4s}, [x2], x3
    st1 {v20.4s,v21.4s,v22.4s,v23.4s}, [x2], x3
    st1 {v24.4s,v25.4s,v26.4s,v27.4s}, [x2], x3
    st1 {v28.4s,v29.4s,v30.4s,v31.4s}, [x2]
    ret
#endif
