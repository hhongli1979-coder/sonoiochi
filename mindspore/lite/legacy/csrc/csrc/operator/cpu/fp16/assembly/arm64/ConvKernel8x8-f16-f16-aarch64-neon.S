#ifdef __aarch64__
#include "common/MSAsmGlobal.h"

.macro compute_block w, ai
    FMLA v10.8h, \w\().8h, v0.h[\ai]
    FMLA v11.8h, \w\().8h, v1.h[\ai]
    FMLA v12.8h, \w\().8h, v2.h[\ai]
    FMLA v13.8h, \w\().8h, v3.h[\ai]
    FMLA v14.8h, \w\().8h, v4.h[\ai]
    FMLA v15.8h, \w\().8h, v5.h[\ai]
    FMLA v16.8h, \w\().8h, v6.h[\ai]
    FMLA v17.8h, \w\().8h, v7.h[\ai]
.endm

.text
.align 5
asm_function ConvKernel8x8_f16_f16_aarch64_neon
//x0   size_t outputPixSize
//x1   size_t outputChnSize 
//x2   size_t inputChannels
//x3   size_t kernelSize
//x4   const float16_t** ib
//x5   const float16_t* weights
//x6   float16_t* output
//x7   size_t stride
//[sp] float16_t* bias
//[sp + 8] int relu

    STP d15, d14, [sp, -16]
    STP d13, d12, [sp, -32]
    STP d11, d10, [sp, -48]
    STP d9, d8, [sp, -64]
    STP x19, x20, [sp, #-80]
    STP x21, x22, [sp, #-96]

    MOVI v10.2d, #00
    MOVI v11.2d, #00
    MOVI v12.2d, #00
    MOVI v13.2d, #00
    MOVI v14.2d, #00
    MOVI v15.2d, #00
    MOVI v16.2d, #00
    MOVI v17.2d, #00

    MOVI v8.8h, #00
    MOVI v9.8h, #0x46       // 0x4600 is the 6 number
    SHL  v9.8h, v9.8h, 8    // in fp16 hex

    .p2align 5

0:

    MOV x9, x2

    LDR x10, [x4], 8
    LDR x11, [x4], 8
    LDR x12, [x4], 8
    LDR x13, [x4], 8
    LDR x14, [x4], 8
    LDR x15, [x4], 8
    LDR x16, [x4], 8
    LDR x17, [x4], 8

    SUBS x9, x9, 8
    B.LO 2f

    .p2align 5

1:

    LD1 {v27.8h},  [x5], 0x10

    LD1  {v0.8h}, [x10], 0x10
    LD1  {v1.8h}, [x11], 0x10
    LD1  {v2.8h}, [x12], 0x10
    LD1  {v3.8h}, [x13], 0x10
    LD1  {v4.8h}, [x14], 0x10
    LD1  {v5.8h}, [x15], 0x10
    LD1  {v6.8h}, [x16], 0x10
    LD1  {v7.8h}, [x17], 0x10

    LD1 {v28.8h}, [x5], 0x10
    compute_block v27, 0

    LD1 {v27.8h}, [x5], 0x10
    compute_block v28, 1

    LD1 {v28.8h}, [x5], 0x10
    compute_block v27, 2

    LD1 {v27.8h}, [x5], 0x10
    compute_block v28, 3

    LD1 {v28.8h}, [x5], 0x10
    compute_block v27, 4

    LD1 {v27.8h}, [x5], 0x10
    compute_block v28, 5

    LD1 {v28.8h}, [x5], 0x10
    compute_block v27, 6

    SUBS x9, x9, 8
    compute_block v28, 7

    B.HS 1b
    .p2align 5

2:

    CMP x9, -8
    B.EQ 3f

    ADD x19, x9, 8
    MOV x8, xzr

    CMP x19, 4
    B.LO 21f

    LDR d0, [x10], 0x08
    LDR d1, [x11], 0x08
    LDR d2, [x12], 0x08
    LDR d3, [x13], 0x08
    LDR d4, [x14], 0x08
    LDR d5, [x15], 0x08
    LDR d6, [x16], 0x08
    LDR d7, [x17], 0x08

    SUB x19, x19, 4
    ADD x8, x8, 4

    .p2align 5

21:

    CMP x19, 3
    B.LO 22f

    LDR s20, [x10], 0x04
    LDR s21, [x11], 0x04
    LDR s22, [x12], 0x04
    LDR s23, [x13], 0x04
    LDR s24, [x14], 0x04
    LDR s25, [x15], 0x04
    LDR s26, [x16], 0x04
    LDR s27, [x17], 0x04

    LD1 {v20.h}[2], [x10], 0x02
    LD1 {v21.h}[2], [x11], 0x02
    LD1 {v22.h}[2], [x12], 0x02
    LD1 {v23.h}[2], [x13], 0x02
    LD1 {v24.h}[2], [x14], 0x02
    LD1 {v25.h}[2], [x15], 0x02
    LD1 {v26.h}[2], [x16], 0x02
    LD1 {v27.h}[2], [x17], 0x02

    B 24f
    .p2align 5

22:

    CMP x19, 2
    B.LO 23f

    LDR s20, [x10], 0x04
    LDR s21, [x11], 0x04
    LDR s22, [x12], 0x04
    LDR s23, [x13], 0x04
    LDR s24, [x14], 0x04
    LDR s25, [x15], 0x04
    LDR s26, [x16], 0x04
    LDR s27, [x17], 0x04

    B 24f
    .p2align 5

23:

    CMP x19, 1
    B.LO 24f

    LD1 {v20.h}[0], [x10], 0x02
    LD1 {v21.h}[0], [x11], 0x02
    LD1 {v22.h}[0], [x12], 0x02
    LD1 {v23.h}[0], [x13], 0x02
    LD1 {v24.h}[0], [x14], 0x02
    LD1 {v25.h}[0], [x15], 0x02
    LD1 {v26.h}[0], [x16], 0x02
    LD1 {v27.h}[0], [x17], 0x02

    .p2align 5

24:

    CMP x8, 4
    B.EQ 26f
    B.LO 25f

    // > 4
    INS v0.d[1], v20.d[0]
    INS v1.d[1], v21.d[0]
    INS v2.d[1], v22.d[0]
    INS v3.d[1], v23.d[0]
    INS v4.d[1], v24.d[0]
    INS v5.d[1], v25.d[0]
    INS v6.d[1], v26.d[0]
    INS v7.d[1], v27.d[0]

    B 26f
    .p2align 5

25:
    // < 4
    INS v0.d[0], v20.d[0]
    INS v1.d[0], v21.d[0]
    INS v2.d[0], v22.d[0]
    INS v3.d[0], v23.d[0]
    INS v4.d[0], v24.d[0]
    INS v5.d[0], v25.d[0]
    INS v6.d[0], v26.d[0]
    INS v7.d[0], v27.d[0]

    .p2align 5

26:

    LSL x9, x9, 3

    // Channel 0
    LD1 {v27.8h}, [x5], 0x10
    compute_block v27, 0

    CMP x9, -48
    B.LO 3f

    // Channel 1
    LD1 {v28.8h}, [x5], 0x10
    compute_block v28, 1

    B.LS 3f

    // Channel 2
    LD1 {v27.8h}, [x5], 0x10
    compute_block v27, 2

    CMP x9, -32
    B.LO 3f

    // Channel 3
    LD1 {v28.8h}, [x5], 0x10
    compute_block v28, 3

    B.LS 3f

    // Channel 4
    LD1 {v27.8h}, [x5], 0x10
    compute_block v27, 4

    CMP x9, -16
    B.LO 3f

    // Channel 5
    LD1 {v28.8h}, [x5], 0x10
    compute_block v28, 5

    B.LS 3f

    // Channel 6
    LD1 {v27.8h}, [x5], 0x10
    compute_block v27, 6

    .p2align 5

3:

    SUB x3, x3, 1
    CBNZ x3, 0b

    //bias
    //////////////////////

    LDR x16, [sp]
    CMP x16, 0
    B.EQ 31f

    LD1 {v27.8h}, [x16]
    FADD v0.8h, v10.8h, v27.8h
    FADD v1.8h, v11.8h, v27.8h
    FADD v2.8h, v12.8h, v27.8h
    FADD v3.8h, v13.8h, v27.8h
    FADD v4.8h, v14.8h, v27.8h
    FADD v5.8h, v15.8h, v27.8h
    FADD v6.8h, v16.8h, v27.8h
    FADD v7.8h, v17.8h, v27.8h

    B 32f
    .p2align 5

31:

    MOV v0.8h, v10.8h
    MOV v1.8h, v11.8h
    MOV v2.8h, v12.8h
    MOV v3.8h, v13.8h
    MOV v4.8h, v14.8h
    MOV v5.8h, v15.8h
    MOV v6.8h, v16.8h
    MOV v7.8h, v17.8h

    .p2align 5

32:
    //relu

    LDR x22, [sp, 0x08]
    CMP x22, 0
    B.EQ 34f

    CMP x22, 2
    B.EQ 33f

    FMAX v0.8h, v0.8h, v8.8h
    FMAX v1.8h, v1.8h, v8.8h
    FMAX v2.8h, v2.8h, v8.8h
    FMAX v3.8h, v3.8h, v8.8h
    FMAX v4.8h, v4.8h, v8.8h
    FMAX v5.8h, v5.8h, v8.8h
    FMAX v6.8h, v6.8h, v8.8h
    FMAX v7.8h, v7.8h, v8.8h

    B 34f

    .p2align 5

33:

    FMAX v0.8h, v0.8h, v8.8h
    FMAX v1.8h, v1.8h, v8.8h
    FMAX v2.8h, v2.8h, v8.8h
    FMAX v3.8h, v3.8h, v8.8h
    FMAX v4.8h, v4.8h, v8.8h
    FMAX v5.8h, v5.8h, v8.8h
    FMAX v6.8h, v6.8h, v8.8h
    FMAX v7.8h, v7.8h, v8.8h

    FMIN v0.8h, v0.8h, v9.8h
    FMIN v1.8h, v1.8h, v9.8h
    FMIN v2.8h, v2.8h, v9.8h
    FMIN v3.8h, v3.8h, v9.8h
    FMIN v4.8h, v4.8h, v9.8h
    FMIN v5.8h, v5.8h, v9.8h
    FMIN v6.8h, v6.8h, v9.8h
    FMIN v7.8h, v7.8h, v9.8h

    .p2align 5

34:


    //out
    //////////////////////

    LSL x7, x7, 1

    ADD  x9, x6, x7
    CMP x0, 2
    CSEL x9, x6, x9, LO

    ADD x10, x9, x7
    CSEL x10, x9, x10, LS

    ADD x11, x10, x7
    CMP x0, 4
    CSEL x11, x10, x11, LO

    ADD x12, x11, x7
    CSEL x12, x11, x12, LS

    ADD x13, x12, x7
    CMP x0, 6
    CSEL x13, x12, x13, LO

    ADD x14, x13, x7
    CSEL x14, x13, x14, LS

    ADD x15, x14, x7
    CMP x0, 8
    CSEL x15, x14, x15, NE

    CMP x1, 8
    B.NE 4f

    STR q0, [x6]
    STR q1, [x9]
    STR q2, [x10]
    STR q3, [x11]
    STR q4, [x12]
    STR q5, [x13]
    STR q6, [x14]
    STR q7, [x15]

    B 7f
    .p2align 5

4:
    CMP x1, 4
    B.LO 5f

    STR d0, [x6] , 0x08
    STR d1, [x9] , 0x08
    STR d2, [x10], 0x08
    STR d3, [x11], 0x08
    STR d4, [x12], 0x08
    STR d5, [x13], 0x08
    STR d6, [x14], 0x08
    STR d7, [x15], 0x08

    SUB x1, x1, 4
    EXT v0.16b, v0.16b, v0.16b, 8
    EXT v1.16b, v1.16b, v1.16b, 8
    EXT v2.16b, v2.16b, v2.16b, 8
    EXT v3.16b, v3.16b, v3.16b, 8
    EXT v4.16b, v4.16b, v4.16b, 8
    EXT v5.16b, v5.16b, v5.16b, 8
    EXT v6.16b, v6.16b, v6.16b, 8
    EXT v7.16b, v7.16b, v7.16b, 8

    .p2align 5

5:
    CMP x1, 2
    B.LO 6f

    STR s0, [x6] , 0x04
    STR s1, [x9] , 0x04
    STR s2, [x10], 0x04
    STR s3, [x11], 0x04
    STR s4, [x12], 0x04
    STR s5, [x13], 0x04
    STR s6, [x14], 0x04
    STR s7, [x15], 0x04

    SUB x1, x1, 2
    EXT v0.16b, v0.16b, v0.16b, 4
    EXT v1.16b, v1.16b, v1.16b, 4
    EXT v2.16b, v2.16b, v2.16b, 4
    EXT v3.16b, v3.16b, v3.16b, 4
    EXT v4.16b, v4.16b, v4.16b, 4
    EXT v5.16b, v5.16b, v5.16b, 4
    EXT v6.16b, v6.16b, v6.16b, 4
    EXT v7.16b, v7.16b, v7.16b, 4

    .p2align 5

6:
    CMP x1, 1
    B.LO 7f

    STR h0, [x6] 
    STR h1, [x9] 
    STR h2, [x10]
    STR h3, [x11]
    STR h4, [x12]
    STR h5, [x13]
    STR h6, [x14]
    STR h7, [x15]

    .p2align 5
7:

    LDP x21, x22, [sp, -96]
    LDP x19, x20, [sp, -80]
    LDP d9, d8, [sp, -64]
    LDP d11, d10, [sp, -48]
    LDP d13, d12, [sp, -32]
    LDP d15, d14, [sp, -16]

    RET

#endif
