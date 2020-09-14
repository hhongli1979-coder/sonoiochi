#ifdef ENABLE_ARM32

.text
.align 5
.global C4BiasAddRelu6
#ifndef __APPLE__
.type C4BiasAddRelu6, %function
#endif

// void C4BiasAddRelu6(float *dst, const float *input, const float* bias, size_t oc, size_t plane_size, size_t stride)
// r0: dst, r1: input, r2: bias, r3: oc, r4: plane_size, r5: stride
// r4-r8 and q4-q7 must be saved according to https://static.docs.arm.com/ihi0042/i/aapcs32.pdf
C4BiasAddRelu6:
    push {r4-r8}
    vpush {q4, q5}
    add sp, sp, #52

    ldr r4, [sp]
    ldr r5, [sp, #4]
    vmov.i32 q5, #6   // relu6
    vcvt.f32.s32 q5, q5
    LoopOc:
        mov r6, r4  // plan_size
        mov r7, r0  // dst ptr
        vld1.32 {q4}, [r2]!
        cmp r6, #4
        blt Loop1

        Loop4:
            vld1.32 {q0, q1}, [r1]!
            vld1.32 {q2, q3}, [r1]!
            vadd.f32 q0, q0, q4
            vadd.f32 q1, q1, q4
            vadd.f32 q2, q2, q4
            vadd.f32 q3, q3, q4

            vmin.f32 q0, q0, q5
            vmin.f32 q1, q1, q5
            vmin.f32 q2, q2, q5
            vmin.f32 q3, q3, q5

            cmp r3, #4
            bge Write4x4
            cmp r3, #3
            beq Write3x4
            cmp r3, #2
            beq Write2x4

            Write1x4:
                vst1.32 {s0}, [r7]
                add r7, r7, r5
                vst1.32 {s4}, [r7]
                add r7, r7, r5
                vst1.32 {s8}, [r7]
                add r7, r7, r5
                vst1.32 {s12}, [r7]
                add r7, r7, r5
                b WriteEndx4

            Write2x4:
                vst1.32 {d0}, [r7]
                add r7, r7, r5
                vst1.32 {d2}, [r7]
                add r7, r7, r5
                vst1.32 {d4}, [r7]
                add r7, r7, r5
                vst1.32 {d6}, [r7]
                add r7, r7, r5
                b WriteEndx4

            Write3x4:
                vst1.32 {d0}, [r7]
                add r8, r7, #8
                vst1.32 {s2}, [r8]
                add r7, r7, r5

                vst1.32 {d2}, [r7]
                add r8, r7, #8
                vst1.32 {s6}, [r8]
                add r7, r7, r5

                vst1.32 {d4}, [r7]
                add r8, r7, #8
                vst1.32 {s10}, [r8]
                add r7, r7, r5

                vst1.32 {d6}, [r7]
                add r8, r7, #8
                vst1.32 {s14}, [r8]
                add r7, r7, r5
                b WriteEndx4

            Write4x4:
                vst1.32 {q0}, [r7], r5
                vst1.32 {q1}, [r7], r5
                vst1.32 {q2}, [r7], r5
                vst1.32 {q3}, [r7], r5
                b WriteEndx4

            WriteEndx4:
                subs r6, r6, #4
                beq LoopOcEnd
                cmp r6, #4
                blt Loop1
                b Loop4
        Loop1:
            vld1.32 {q0}, [r1]!
            vadd.f32 q0, q0, q4
            vmin.f32 q0, q0, q5

            cmp r3, #4
            bge Write4
            cmp r3, #3
            beq Write3
            cmp r3, #2
            beq Write2

            Write1:
                vst1.32 {s0}, [r7]
                add r7, r7, r5
                b WriteEndx1

            Write2:
                vst1.32 {d0}, [r7]
                add r7, r7, r5
                b WriteEndx1

            Write3:
                vst1.32 {d0}, [r7]
                add r8, r7, #8
                vst1.32 {s2}, [r8]
                add r7, r7, r5
                b WriteEndx1

            Write4:
                vst1.32 {q1}, [r7], r5
                b WriteEndx1

            WriteEndx1:
                subs r6, r6, #1
                bne Loop1
        LoopOcEnd:
            subs r3, r3, #4
            add r0, r0, #16
            bne LoopOc
    LoopEnd:
        sub sp, sp, #52
        vpop {q4, q5}
        pop {r4-r8}
        bx lr
#endif
