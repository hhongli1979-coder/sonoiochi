#ifdef ENABLE_ARM32
#include "nnacl/assembly_global.h"

.text
.align 5

// void MatVecMulFp32(const float *a, const float *b, float *c, const float *bias, int act_type, int depth, int col)
// r0: a
// r1: b
// r2: c
// r3: bias
// r4: act_type
// r5: depth
// r6: col

asm_function MatVecMulFp32Neon32
  // r4-r8 and q4-q7 must be saved according to https://static.docs.arm.com/ihi0042/i/aapcs32.pdf
  push {r0-r8, r9, r10, r11, lr}
  add sp, sp, #52

  ldr r4, [sp]
  ldr r5, [sp, #4]
  ldr r6, [sp, #8]

  mov r10, #4
  mov r11, #8
  mul r10, r10, r11  // stride = 8 * sizeof(float)
  mul r11, r5, r10 // stride * depth

  cmp r6, #8
  blt Col1Loop

Col8Loop:
  mov r7, r0    // reload a(vector) ptr
  mov r9, r1    // reload b(matrix) ptr
  mov r8, r5    // reload depth value

  veor q11, q11, q11
  veor q12, q12, q12

  cmp r8, #4
  blt Col8Depth1

  vld1.f32 {q0}, [r7]!  // load 4 float data from a
  vld1.f32 {q1, q2}, [r9]!  // load data for b
  vld1.f32 {q3, q4}, [r9]!
  vld1.f32 {q5, q6}, [r9]!
  vld1.f32 {q7, q8}, [r9]!

  Col8Depth4:
    vmul.f32 q9, q1, d0[0]
    vadd.f32 q11, q11, q9
    vmul.f32 q9, q2, d0[0]
    vadd.f32 q12, q12, q9
    vmul.f32 q9, q3, d0[1]
    vadd.f32 q11, q11, q9
    vmul.f32 q10, q4, d0[1]
    vadd.f32 q12, q12, q10

    vld1.f32 {q1, q2}, [r9]!  // load data for b
    vld1.f32 {q3, q4}, [r9]!

    vmul.f32 q9, q5, d1[0]
    vadd.f32 q11, q11, q9
    vmul.f32 q10, q6, d1[0]
    vadd.f32 q12, q12, q10
    vmul.f32 q9, q7, d1[1]
    vadd.f32 q11, q11, q9
    vmul.f32 q10, q8, d1[1]
    vadd.f32 q12, q12, q10

    vld1.f32 {q5, q6}, [r9]!
    vld1.f32 {q7, q8}, [r9]!
    vld1.f32 {q0}, [r7]!  // load 4 float data from a

    sub r8, r8, #4
    cmp r8, #4
    bgt Col8Depth4


  vmul.f32 q9, q1, d0[0]
  vadd.f32 q11, q11, q9
  vmul.f32 q9, q2, d0[0]
  vadd.f32 q12, q12, q9
  vmul.f32 q9, q3, d0[1]
  vadd.f32 q11, q11, q9
  vmul.f32 q10, q4, d0[1]
  vadd.f32 q12, q12, q10
  vmul.f32 q9, q5, d1[0]
  vadd.f32 q11, q11, q9
  vmul.f32 q10, q6, d1[0]
  vadd.f32 q12, q12, q10
  vmul.f32 q9, q7, d1[1]
  vadd.f32 q11, q11, q9
  vmul.f32 q10, q8, d1[1]
  vadd.f32 q12, q12, q10

  sub r8, r8, #4
  cmp r8, #0
  beq Col8End

  Col8Depth1:
    vld1.f32 {d0[0]}, [r7]!
    vld1.f32 {q1}, [r9]!
    vld1.f32 {q2}, [r9]!
    vmul.f32 q9, q1, d0[0]
    vadd.f32 q11, q11, q9
    vmul.f32 q10, q2, d0[0]
    vadd.f32 q12, q12, q10
    subs r8, r8, #1
    bne Col8Depth1

  Col8End:
    cmp r3, #0
    beq Col8Activation
    vld1.f32 {q13}, [r3]!
    vadd.f32 q11, q11, q13
    vld1.f32 {q13}, [r3]!
    vadd.f32 q12, q12, q13

  Col8Activation:
    cmp r4, #3
    beq Col8Relu6
    cmp r4, #1
    beq Col8Relu
    b Col8Write

  Col8Relu6:
    vmov.i32 q13, #6
    vcvt.f32.s32 q13, q13
    vmin.f32 q11, q11, q13
    vmin.f32 q12, q12, q13

  Col8Relu:
    veor q13, q13, q13
    vmax.f32 q11, q11, q13
    vmax.f32 q12, q12, q13

  Col8Write:
    vst1.f32 {q11}, [r2]!
    vst1.f32 {q12}, [r2]!
    subs r6, r6, #8
    beq End
    add r1, r1, r11
    cmp r6, #8
    bge Col8Loop

Col1Loop:
  mov r7, r0    // reload a(vector) ptr
  mov r9, r1    // reload b(matrix) ptr
  mov r8, r5    // reload depth value
  veor q10, q10, q10
  veor q13, q13, q13
  veor q15, q15, q15

  cmp r8, #4
  blt Col1Depth1

  Col1Depth4:
    vld1.f32 {q0}, [r7]!
    vld1.f32 {q1}, [r9]!

    vmla.f32 q10, q1, q0
    sub r8, r8, #4
    cmp r8, #4
    bge Col1Depth4

  vpadd.f32 d24, d20, d22
  vpadd.f32 d25, d21, d23
  vadd.f32 d30, d24, d25
  cmp r8, #0
  beq Col1End

  Col1Depth1:
    vld1.f32 {d0[0]}, [r7]!
    vld1.f32 {d2[0]}, [r9]!

    vmla.f32 d30, d2, d0[0]
    subs r8, r8, #1
    bne Col1Depth1

  Col1End:
    cmp r3, #0
    beq Col1Activation
    vld1.f32 {d28[0]}, [r3]!
    vadd.f32 d30, d30, d28

  Col1Activation:
    cmp r4, #3
    beq Col1Relu6
    cmp r4, #1
    beq Col1Relu
    b Col1Write

  Col1Relu6:
    vmov.i32 d26, #6
    vcvt.f32.s32 d26, d26
    vmin.f32 d30, d30, d26

  Col1Relu:
    veor d24, d24, d24
    vmax.f32 d30, d30, d24

  Col1Write:
    vst1.f32 {d30[0]}, [r2]!
    subs r6, r6, #1
    beq End
    add r1, r1, r10
    b Col1Loop

End:
  sub sp, sp, #52
  pop {r0-r8, r9, r10, r11, pc}
#endif