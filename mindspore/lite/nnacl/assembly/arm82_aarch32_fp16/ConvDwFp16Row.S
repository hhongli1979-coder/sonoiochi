#ifdef ENABLE_ARM82_A321
#include "nnacl/assembly_global.h"

.text
.align 5
.global ConvDwFp16Row
#ifndef __APPLE__
.type ConvDwFp16Row, %function
#endif

// void ConvDwFp16Row(float16_t* output_ptr, const float16_t* input_ptr,const float16_t* filter_ptr,
//                    size_t num_pixels, size_t input_channel, size_t input_step)
// r0: output_ptr, r1: input_ptr, r2: filter_ptr, r3: num_pixels,
// r4: input_channel, r5: input_step
asm_function ConvDwFp16Row
    // r13(sp) and r15(pc) can not be used!!
    // r4-r8 and q4-q7 must be saved according to https://static.docs.arm.com/ihi0042/i/aapcs32.pdf
    push {r4-r8, lr}
    vpush {q4-q7}
    add sp, sp, #88
    cmp r3, #0
    beq End

    mov r9, r0
    add r5, r5, r5
    mov r7, r1

LoopPixel:
    mov r6, r2  // weight_tmp
    ldr r4, [sp]  // channel_tmp

    cmp r4, #16
    bge LoopC16
    cmp r4, #8
    bge LoopC8
    cmp r4, #1
    bge LoopC
    b LoopCEnd

    LoopC16:
        vld1.16 {q0, q1}, [r4]!
        vld1.16 {q2, q3}, [r4]!

        vld1.16 {q4, q5}, [r1]!
        vld1.16 {q6, q7}, [r1]!

        mov r8, r0
        vld1.16 {q8, q9}, [r0]!
        vld1.16 {q10, q11}, [r0]!

        vmla.f16 q8, q0, q4
        vmla.f16 q9, q1, q5
        vmla.f16 q10, q2, q6
        vmla.f16 11, q3, q7

        vld1.16 {q8, q9}, [r8]!
        vld1.16 {q10, q11}, [r8]!

        sub r4, r4, #16
        cmp r4, #16
        bge LoopC16
        cmp r4, #8
        bge LoopC8
        cmp r4, #1
        bge LoopC
        b LoopCEnd

    LoopC8:


    LoopC:


    LoopCEnd:
        subq $1, %rcx // num_pixel -= 1
        cmpq $0, %rcx
        je End
        addq %r9, %r13
        jmp LoopPixel

End:
    sub sp, sp, #88
    vpop {v4-v8}
    pop {r4-r8, pc}
#endif
