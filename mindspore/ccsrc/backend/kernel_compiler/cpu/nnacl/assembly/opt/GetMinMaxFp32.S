#ifdef ENABLE_ARM64
#include "nnacl/assembly_global.h"
.text
.align 5

// void CalculateMinMaxFp32(const float *data, int count, float *real_min, float *real_max);
// x0: data
// w1: count
// x2: real_min
// x3: real_max

asm_function CalculateMinMaxFp32
    sub sp, sp, #224
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [sp], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [sp], #64
    stp x19, x20, [sp], #16
    stp x21, x22, [sp], #16
    stp x23, x24, [sp], #16
    stp x25, x26, [sp], #16
    stp x27, x28, [sp], #16
    stp x29, x30, [sp], #16

    mov x4, x0 // reload data
    mov w5, w1 // reload count

    ld1 {v31.4s}, [x4] // min
    ld1 {v30.4s}, [x4], #16 // max
    subs w5, w5, #4
    bgt LoopCount

    LoopCount:
        ld1 {v0.4s}, [x4], #16
        fmin v31.4s, v31.4s, v0.4s
        fmax v30.4s, v30.4s, v0.4s
        subs w5, w5, #4
        bgt LoopCount

    //fminv v31.s[0], v31.4s
    //fmaxv v30.s[0], v31.4s

    st1 {v31.4s}, [x2]
    st1 {v30.4s}, [x3]

LoopRowEnd:
  sub sp, sp, #224
  ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [sp], #64
  ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [sp], #64
  ldp x19, x20, [sp], #16
  ldp x21, x22, [sp], #16
  ldp x23, x24, [sp], #16
  ldp x25, x26, [sp], #16
  ldp x27, x28, [sp], #16
  ldp x29, x30, [sp], #16
  ret

#endif
