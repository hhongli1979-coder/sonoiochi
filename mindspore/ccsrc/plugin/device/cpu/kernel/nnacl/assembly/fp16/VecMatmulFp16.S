/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"

.text
.align 5

// void VecMatmulFp16Neon64(const float *a, const float *b, float *c, const float *bias, int act_type, int depth, int col)
// x0: a
// x1: b
// x2: c
// x3: bias
// w4: act_type
// w5: depth
// w6: col

asm_default_function VecMatmulFp16Neon64
    sub sp, sp, #16
    stp x29, x30, [sp], #16

    dup v1.2d, xzr
    mov w7, #6
    dup v2.8h, w7
    scvtf v2.8h, v2.8h
    subs w6, w6, #16
    blt Loop1xNStart
    Loop1x16Start:
        bl Compute1x16Unit
        st1 {v24.8h, v25.8h}, [x2], #32
        subs w6, w6, #16
        bge Loop1x16Start
        b Loop1xNStart

    Compute1x16Unit:
        mov x7, x0     // reload a-ptr
        mov w8, w5     // reset depth
        dup v24.2d, xzr
        dup v25.2d, xzr
        dup v26.2d, xzr
        dup v27.2d, xzr
        dup v28.2d, xzr
        dup v29.2d, xzr
        dup v30.2d, xzr
        dup v31.2d, xzr
        cbz x3, Compute1x16Enter
        ld1 {v24.8h, v25.8h}, [x3], #32
        Compute1x16Enter:
            subs w8, w8, #4
            blt Compute1x16Tail
            Compute1x16:
                prfm pldl1keep, [x7, #632]
                ld1 {v0.4h}, [x7], #8
                prfm pldl1strm, [x1, #632]
                ld1 {v16.8h, v17.8h, v18.8h, v19.8h}, [x1], #64
                ld1 {v20.8h, v21.8h, v22.8h, v23.8h}, [x1], #64
                fmla v24.8h, v16.8h, v0.h[0]
                fmla v25.8h, v17.8h, v0.h[0]
                fmla v26.8h, v18.8h, v0.h[1]
                fmla v27.8h, v19.8h, v0.h[1]
                fmla v28.8h, v20.8h, v0.h[2]
                fmla v29.8h, v21.8h, v0.h[2]
                fmla v30.8h, v22.8h, v0.h[3]
                fmla v31.8h, v23.8h, v0.h[3]
                subs w8, w8, #4
                bge Compute1x16
            Compute1x16Tail:
                add w8, w8, #4
                cbz w8, Compute1x16UnionTail
                Compute1x16DepthTail:
                    ld1 {v0.h}[0], [x7], #2
                    ld1 {v16.8h, v17.8h}, [x1], #32
                    fmla v24.8h, v16.8h, v0.h[0]
                    fmla v25.8h, v17.8h, v0.h[0]
                    subs w8, w8, #1
                    bgt Compute1x16DepthTail
                Compute1x16UnionTail:
                    fadd v24.8h, v24.8h, v26.8h
                    fadd v25.8h, v25.8h, v27.8h
                    fadd v28.8h, v28.8h, v30.8h
                    fadd v29.8h, v29.8h, v31.8h
                    fadd v24.8h, v24.8h, v28.8h
                    fadd v25.8h, v25.8h, v29.8h
                Act1x16:
                    cmp x4, #3
                    beq Relu61x16
                    cmp x4, #1
                    beq Relu1x16
                    b Return1x16
                Relu61x16:
                    fmin v24.8h, v24.8h, v2.8h
                    fmin v25.8h, v25.8h, v2.8h
                    fmax v24.8h, v24.8h, v1.8h
                    fmax v25.8h, v25.8h, v1.8h
                    b Return1x16
                Relu1x16:
                    fmax v24.8h, v24.8h, v1.8h
                    fmax v25.8h, v25.8h, v1.8h
                Return1x16:
                    ret

    Loop1xNStart:
        adds w6, w6, #16
        cbz w6, End
        cmp w6, #8
        ble Compute1x8Unit
        bl Compute1x16Unit
        st1 {v24.8h}, [x2], #16
        st1 {v25.h}[0], [x2], #2
        cmp w6, #1
        beq End
        st1 {v25.h}[1], [x2], #2
        cmp w6, #2
        beq End
        st1 {v25.h}[2], [x2], #2
        cmp w6, #3
        beq End
        st1 {v25.h}[3], [x2], #2
        cmp w6, #4
        beq End
        st1 {v25.h}[4], [x2], #2
        cmp w6, #5
        beq End
        st1 {v25.h}[5], [x2], #2
        cmp w6, #6
        beq End
        st1 {v25.h}[6], [x2], #2
        b End

    Compute1x8Unit:
        mov x7, x0     // reload a-ptr
        mov w8, w5     // reset depth
        dup v24.2d, xzr
        dup v26.2d, xzr
        dup v28.2d, xzr
        dup v30.2d, xzr
        cbz x3, Compute1x8Enter
        ld1 {v24.8h}, [x3], #16

        Compute1x8Enter:
            subs w8, w8, #4
            blt Compute1x8Tail
            Compute1x8:
                ld1 {v0.4h}, [x7], #8
                ld1 {v16.8h, v17.8h, v18.8h, v19.8h}, [x1], #64
                ld1 {v20.8h, v21.8h, v22.8h, v23.8h}, [x1], #64
                fmla v24.8h, v16.8h, v0.h[0]
                fmla v26.8h, v18.8h, v0.h[1]
                fmla v28.8h, v20.8h, v0.h[2]
                fmla v30.8h, v22.8h, v0.h[3]
                subs w8, w8, #4
                bge Compute1x8
            Compute1x8Tail:
                add w8, w8, #4
                cbz w8, Compute1x8UnionTail
                Compute1x8DepthTail:
                    ld1 {v0.h}[0], [x7], #2
                    ld1 {v16.8h}, [x1], #16
                    add x1, x1, #16
                    fmla v24.8h, v16.8h, v0.h[0]
                    subs w8, w8, #1
                    bgt Compute1x8DepthTail
                Compute1x8UnionTail:
                    fadd v24.8h, v24.8h, v26.8h
                    fadd v28.8h, v28.8h, v30.8h
                    fadd v24.8h, v24.8h, v28.8h
                Act1x8:
                    cmp x4, #3
                    beq Relu61x8
                    cmp x4, #1
                    beq Relu1x8
                    b Write
                Relu61x8:
                    fmin v24.8h, v24.8h, v2.8h
                    fmax v24.8h, v24.8h, v1.8h
                    b Write
                Relu1x8:
                    fmax v24.8h, v24.8h, v1.8h
                Write:
                    st1 {v24.h}[0], [x2], #2
                    cmp w6, #1
                    beq End
                    st1 {v24.h}[1], [x2], #2
                    cmp w6, #2
                    beq End
                    st1 {v24.h}[2], [x2], #2
                    cmp w6, #3
                    beq End
                    st1 {v24.h}[3], [x2], #2
                    cmp w6, #4
                    beq End
                    st1 {v24.h}[4], [x2], #2
                    cmp w6, #5
                    beq End
                    st1 {v24.h}[5], [x2], #2
                    cmp w6, #6
                    beq End
                    st1 {v24.h}[6], [x2], #2
                    b End

    End:
        sub sp, sp, #16
        ldp x29, x30, [sp], #16
        ret
#endif
