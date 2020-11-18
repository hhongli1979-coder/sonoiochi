#ifdef __aarch64__
    .text
    .align 5
    .global MatmulInt8Opt
#ifndef __APPLE__
    .type MatmulInt8Opt, %function
#endif

//void MatmulInt8Opt(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep, const int *a_sums,
//                      const int *bias, int act_min, int act_max, int out_zp, int32_t *multiplier, int32_t *left_shift,
//                      int32_t *right_shift, size_t stride, size_t filter_peroc)

// x0: a(left matrix ptr)
// x1: b(right matrix ptr)
// x2: out ptr
// x3: row
// x4: col
// x5: deep
// x6: a_sums
// x7: bias
// w8: act_min
// w9: act_max
// w10: out_zp
// x11: multiplier
// x12: left_shift
// x13: right_shift
// x14: stride
// x15: filter_peroc

MatmulInt8Opt:
  sub sp, sp, #80
  stp x19, x20, [sp], #16
  stp x21, x22, [sp], #16
  stp x23, x24, [sp], #16
  stp x25, x26, [sp], #16
  stp x27, x28, [sp], #16

  ldr w8, [sp]
  ldr w9, [sp, #8]
  ldr w10, [sp, #16]
  ldr x11, [sp, #24]
  ldr x12, [sp, #32]
  ldr x13, [sp, #40]
  ldr x14, [sp, #48]
  ldr x15, [sp, #56]

  mov x23, #8
  mul x23, x23, x5 // lhs step
  mov x24, #8
  mul x24, x24, x14 // dst step
  cbz x15, LoopRowStart
  lsl x15, x14, #2
  add x15, x15, #28
  and x15, x15, 0xffffffffffffffe0 // input_sum step, UP_ROUND by 8
  mov x28, #8
  mul x28, x28, x15

LoopRowStart:
    cmp x3, #4
    ble LoopRow4

LoopRow:
    mov x16, x1 // reload rhs ptr
    mov x17, x4 // reload rhs col
    mov x18, x7 // reload bias ptr
    mov x25, x6 // reload input_sum ptr
    mov x27, x2 // reload dst ptr

    LoopCol:
        mov x19, x27 // reload dst ptr
        mov x20, x0 // reload lhs ptr
        mov x21, x5 // reload depth

        cmp x17, #4
        ble LoopDepthStartHalf

        LoopDepthStart:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smull v16.4s, v3.4h, v2.h[0]
            smull2 v17.4s, v3.8h, v2.h[0]
            smull v18.4s, v3.4h, v2.h[1]
            smull2 v19.4s, v3.8h, v2.h[1]
            smull v20.4s, v3.4h, v2.h[2]
            smull2 v21.4s, v3.8h, v2.h[2]
            smull v22.4s, v3.4h, v2.h[3]
            smull2 v23.4s, v3.8h, v2.h[3]
            smull v24.4s, v3.4h, v2.h[4]
            smull2 v25.4s, v3.8h, v2.h[4]
            smull v26.4s, v3.4h, v2.h[5]
            smull2 v27.4s, v3.8h, v2.h[5]
            smull v28.4s, v3.4h, v2.h[6]
            smull2 v29.4s, v3.8h, v2.h[6]
            smull v30.4s, v3.4h, v2.h[7]
            smull2 v31.4s, v3.8h, v2.h[7]

            subs x21, x21, #1
            beq Bias

        LoopDepth:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smlal v16.4s, v3.4h, v2.h[0]
            smlal2 v17.4s, v3.8h, v2.h[0]
            smlal v18.4s, v3.4h, v2.h[1]
            smlal2 v19.4s, v3.8h, v2.h[1]
            smlal v20.4s, v3.4h, v2.h[2]
            smlal2 v21.4s, v3.8h, v2.h[2]
            smlal v22.4s, v3.4h, v2.h[3]
            smlal2 v23.4s, v3.8h, v2.h[3]
            smlal v24.4s, v3.4h, v2.h[4]
            smlal2 v25.4s, v3.8h, v2.h[4]
            smlal v26.4s, v3.4h, v2.h[5]
            smlal2 v27.4s, v3.8h, v2.h[5]
            smlal v28.4s, v3.4h, v2.h[6]
            smlal2 v29.4s, v3.8h, v2.h[6]
            smlal v30.4s, v3.4h, v2.h[7]
            smlal2 v31.4s, v3.8h, v2.h[7]

            subs x21, x21, #1
            bgt LoopDepth

        Bias:
            cbz x7, NoReadBias
            ld1 {v0.4s, v1.4s}, [x18], #32
            add v16.4s, v16.4s, v0.4s
            add v17.4s, v17.4s, v1.4s
            add v18.4s, v18.4s, v0.4s
            add v19.4s, v19.4s, v1.4s
            add v20.4s, v20.4s, v0.4s
            add v21.4s, v21.4s, v1.4s
            add v22.4s, v22.4s, v0.4s
            add v23.4s, v23.4s, v1.4s
            add v24.4s, v24.4s, v0.4s
            add v25.4s, v25.4s, v1.4s
            add v26.4s, v26.4s, v0.4s
            add v27.4s, v27.4s, v1.4s
            add v28.4s, v28.4s, v0.4s
            add v29.4s, v29.4s, v1.4s
            add v30.4s, v30.4s, v0.4s
            add v31.4s, v31.4s, v1.4s

        NoReadBias:
            cbnz x15, PerChannel
            ld1r {v0.4s}, [x25], #4
            ld1r {v1.4s}, [x25], #4
            ld1r {v2.4s}, [x25], #4
            ld1r {v3.4s}, [x25], #4
            sub v16.4s, v16.4s, v0.4s
            sub v17.4s, v17.4s, v0.4s
            sub v18.4s, v18.4s, v1.4s
            sub v19.4s, v19.4s, v1.4s
            ld1r {v4.4s}, [x25], #4
            ld1r {v5.4s}, [x25], #4
            sub v20.4s, v20.4s, v2.4s
            sub v21.4s, v21.4s, v2.4s
            sub v22.4s, v22.4s, v3.4s
            sub v23.4s, v23.4s, v3.4s
            ld1r {v6.4s}, [x25], #4
            ld1r {v7.4s}, [x25], #4

            sub v24.4s, v24.4s, v4.4s
            sub v25.4s, v25.4s, v4.4s
            sub v26.4s, v26.4s, v5.4s
            sub v27.4s, v27.4s, v5.4s
            sub v28.4s, v28.4s, v6.4s
            sub v29.4s, v29.4s, v6.4s
            sub v30.4s, v30.4s, v7.4s
            sub v31.4s, v31.4s, v7.4s

            ld1r {v0.4s}, [x12]
            mov v1.16b, v0.16b
            ld1r {v2.4s}, [x11]
            mov v3.16b, v2.16b
            ld1r {v4.4s}, [x13]
            mov v5.16b, v4.16b

            b Quantization

        PerChannel:
            mov x26, x25
            add x25, x25, #32
            ld1 {v0.4s, v1.4s}, [x26], x15
            ld1 {v2.4s, v3.4s}, [x26], x15
            ld1 {v4.4s, v5.4s}, [x26], x15
            ld1 {v6.4s, v7.4s}, [x26], x15
            sub v16.4s, v16.4s, v0.4s
            sub v17.4s, v17.4s, v1.4s
            sub v18.4s, v18.4s, v2.4s
            sub v19.4s, v19.4s, v3.4s
            ld1 {v0.4s, v1.4s}, [x26], x15
            ld1 {v2.4s, v3.4s}, [x26], x15
            sub v20.4s, v20.4s, v4.4s
            sub v21.4s, v21.4s, v5.4s
            sub v22.4s, v22.4s, v6.4s
            sub v23.4s, v23.4s, v7.4s
            ld1 {v4.4s, v5.4s}, [x26], x15
            ld1 {v6.4s, v7.4s}, [x26]
            sub v24.4s, v24.4s, v0.4s
            sub v25.4s, v25.4s, v1.4s
            sub v26.4s, v26.4s, v2.4s
            sub v27.4s, v27.4s, v3.4s
            sub v28.4s, v28.4s, v4.4s
            sub v29.4s, v29.4s, v5.4s
            sub v30.4s, v30.4s, v6.4s
            sub v31.4s, v31.4s, v7.4s

            ld1 {v0.4s, v1.4s}, [x12], #32
            ld1 {v2.4s, v3.4s}, [x11], #32
            ld1 {v4.4s, v5.4s}, [x13], #32

        Quantization:
            sqshl v16.4s, v16.4s, v0.4s
            sqshl v17.4s, v17.4s, v1.4s
            sqshl v18.4s, v18.4s, v0.4s
            sqshl v19.4s, v19.4s, v1.4s
            sqshl v20.4s, v20.4s, v0.4s
            sqshl v21.4s, v21.4s, v1.4s
            sqshl v22.4s, v22.4s, v0.4s
            sqshl v23.4s, v23.4s, v1.4s
            sqshl v24.4s, v24.4s, v0.4s
            sqshl v25.4s, v25.4s, v1.4s
            sqshl v26.4s, v26.4s, v0.4s
            sqshl v27.4s, v27.4s, v1.4s
            sqshl v28.4s, v28.4s, v0.4s
            sqshl v29.4s, v29.4s, v1.4s
            sqshl v30.4s, v30.4s, v0.4s
            sqshl v31.4s, v31.4s, v1.4s

            sqrdmulh v16.4s, v16.4s, v2.4s
            sqrdmulh v17.4s, v17.4s, v3.4s
            sqrdmulh v18.4s, v18.4s, v2.4s
            sqrdmulh v19.4s, v19.4s, v3.4s
            sqrdmulh v20.4s, v20.4s, v2.4s
            sqrdmulh v21.4s, v21.4s, v3.4s
            sqrdmulh v22.4s, v22.4s, v2.4s
            sqrdmulh v23.4s, v23.4s, v3.4s
            sqrdmulh v24.4s, v24.4s, v2.4s
            sqrdmulh v25.4s, v25.4s, v3.4s
            sqrdmulh v26.4s, v26.4s, v2.4s
            sqrdmulh v27.4s, v27.4s, v3.4s
            sqrdmulh v28.4s, v28.4s, v2.4s
            sqrdmulh v29.4s, v29.4s, v3.4s
            sqrdmulh v30.4s, v30.4s, v2.4s
            sqrdmulh v31.4s, v31.4s, v3.4s

            and v0.16b, v4.16b, v16.16b
            sshr v0.4s, v0.4s, #31
            sqadd v16.4s, v16.4s, v0.4s
            srshl v16.4s, v16.4s, v4.4s
            and v1.16b, v5.16b, v17.16b
            sshr v1.4s, v1.4s, #31
            sqadd v17.4s, v17.4s, v1.4s
            srshl v17.4s, v17.4s, v5.4s
            and v2.16b, v4.16b, v18.16b
            sshr v2.4s, v2.4s, #31
            sqadd v18.4s, v18.4s, v2.4s
            srshl v18.4s, v18.4s, v4.4s
            and v3.16b, v5.16b, v19.16b
            sshr v3.4s, v3.4s, #31
            sqadd v19.4s, v19.4s, v3.4s
            srshl v19.4s, v19.4s, v5.4s

            and v0.16b, v4.16b, v20.16b
            sshr v0.4s, v0.4s, #31
            sqadd v20.4s, v20.4s, v0.4s
            srshl v20.4s, v20.4s, v4.4s
            and v1.16b, v5.16b, v21.16b
            sshr v1.4s, v1.4s, #31
            sqadd v21.4s, v21.4s, v1.4s
            srshl v21.4s, v21.4s, v5.4s
            and v2.16b, v4.16b, v22.16b
            sshr v2.4s, v2.4s, #31
            sqadd v22.4s, v22.4s, v2.4s
            srshl v22.4s, v22.4s, v4.4s
            and v3.16b, v5.16b, v23.16b
            sshr v3.4s, v3.4s, #31
            sqadd v23.4s, v23.4s, v3.4s
            srshl v23.4s, v23.4s, v5.4s

            and v0.16b, v4.16b, v24.16b
            sshr v0.4s, v0.4s, #31
            sqadd v24.4s, v24.4s, v0.4s
            srshl v24.4s, v24.4s, v4.4s
            and v1.16b, v5.16b, v25.16b
            sshr v1.4s, v1.4s, #31
            sqadd v25.4s, v25.4s, v1.4s
            srshl v25.4s, v25.4s, v5.4s
            and v2.16b, v4.16b, v26.16b
            sshr v2.4s, v2.4s, #31
            sqadd v26.4s, v26.4s, v2.4s
            srshl v26.4s, v26.4s, v4.4s
            and v3.16b, v5.16b, v27.16b
            sshr v3.4s, v3.4s, #31
            sqadd v27.4s, v27.4s, v3.4s
            srshl v27.4s, v27.4s, v5.4s

            and v0.16b, v4.16b, v28.16b
            sshr v0.4s, v0.4s, #31
            sqadd v28.4s, v28.4s, v0.4s
            srshl v28.4s, v28.4s, v4.4s
            and v1.16b, v5.16b, v29.16b
            sshr v1.4s, v1.4s, #31
            sqadd v29.4s, v29.4s, v1.4s
            srshl v29.4s, v29.4s, v5.4s
            and v2.16b, v4.16b, v30.16b
            sshr v2.4s, v2.4s, #31
            sqadd v30.4s, v30.4s, v2.4s
            srshl v30.4s, v30.4s, v4.4s
            and v3.16b, v5.16b, v31.16b
            sshr v3.4s, v3.4s, #31
            sqadd v31.4s, v31.4s, v3.4s
            srshl v31.4s, v31.4s, v5.4s

            // zp
            dup v6.4s, w10
            add v16.4s, v16.4s, v6.4s
            add v17.4s, v17.4s, v6.4s
            add v18.4s, v18.4s, v6.4s
            add v19.4s, v19.4s, v6.4s
            add v20.4s, v20.4s, v6.4s
            add v21.4s, v21.4s, v6.4s
            add v22.4s, v22.4s, v6.4s
            add v23.4s, v23.4s, v6.4s
            add v24.4s, v24.4s, v6.4s
            add v25.4s, v25.4s, v6.4s
            add v26.4s, v26.4s, v6.4s
            add v27.4s, v27.4s, v6.4s
            add v28.4s, v28.4s, v6.4s
            add v29.4s, v29.4s, v6.4s
            add v30.4s, v30.4s, v6.4s
            add v31.4s, v31.4s, v6.4s

            // min
            dup v0.4s, w8
            smax v16.4s, v16.4s, v0.4s
            smax v17.4s, v17.4s, v0.4s
            smax v18.4s, v18.4s, v0.4s
            smax v19.4s, v19.4s, v0.4s
            smax v20.4s, v20.4s, v0.4s
            smax v21.4s, v21.4s, v0.4s
            smax v22.4s, v22.4s, v0.4s
            smax v23.4s, v23.4s, v0.4s
            smax v24.4s, v24.4s, v0.4s
            smax v25.4s, v25.4s, v0.4s
            smax v26.4s, v26.4s, v0.4s
            smax v27.4s, v27.4s, v0.4s
            smax v28.4s, v28.4s, v0.4s
            smax v29.4s, v29.4s, v0.4s
            smax v30.4s, v30.4s, v0.4s
            smax v31.4s, v31.4s, v0.4s

            // max
            dup v1.4s, w9
            smin v16.4s, v16.4s, v1.4s
            smin v17.4s, v17.4s, v1.4s
            smin v18.4s, v18.4s, v1.4s
            smin v19.4s, v19.4s, v1.4s
            smin v20.4s, v20.4s, v1.4s
            smin v21.4s, v21.4s, v1.4s
            smin v22.4s, v22.4s, v1.4s
            smin v23.4s, v23.4s, v1.4s
            smin v24.4s, v24.4s, v1.4s
            smin v25.4s, v25.4s, v1.4s
            smin v26.4s, v26.4s, v1.4s
            smin v27.4s, v27.4s, v1.4s
            smin v28.4s, v28.4s, v1.4s
            smin v29.4s, v29.4s, v1.4s
            smin v30.4s, v30.4s, v1.4s
            smin v31.4s, v31.4s, v1.4s

            sqxtn v16.4h, v16.4s
            sqxtn2 v16.8h, v17.4s
            sqxtn v0.8b, v16.8h
            sqxtn v18.4h, v18.4s
            sqxtn2 v18.8h, v19.4s
            sqxtn v1.8b, v18.8h

            sqxtn v20.4h, v20.4s
            sqxtn2 v20.8h, v21.4s
            sqxtn v2.8b, v20.8h
            sqxtn v22.4h, v22.4s
            sqxtn2 v22.8h, v23.4s
            sqxtn v3.8b, v22.8h

            sqxtn v24.4h, v24.4s
            sqxtn2 v24.8h, v25.4s
            sqxtn v4.8b, v24.8h
            sqxtn v26.4h, v26.4s
            sqxtn2 v26.8h, v27.4s
            sqxtn v5.8b, v26.8h

            sqxtn v28.4h, v28.4s
            sqxtn2 v28.8h, v29.4s
            sqxtn v6.8b, v28.8h
            sqxtn v30.4h, v30.4s
            sqxtn2 v30.8h, v31.4s
            sqxtn v7.8b, v30.8h

            b WriteStart

        LoopDepthStartHalf:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smull v16.4s, v3.4h, v2.h[0]
            smull v18.4s, v3.4h, v2.h[1]
            smull v20.4s, v3.4h, v2.h[2]
            smull v22.4s, v3.4h, v2.h[3]
            smull v24.4s, v3.4h, v2.h[4]
            smull v26.4s, v3.4h, v2.h[5]
            smull v28.4s, v3.4h, v2.h[6]
            smull v30.4s, v3.4h, v2.h[7]

            subs x21, x21, #1
            beq BiasHalf

        LoopDepthHalf:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smlal v16.4s, v3.4h, v2.h[0]
            smlal v18.4s, v3.4h, v2.h[1]
            smlal v20.4s, v3.4h, v2.h[2]
            smlal v22.4s, v3.4h, v2.h[3]
            smlal v24.4s, v3.4h, v2.h[4]
            smlal v26.4s, v3.4h, v2.h[5]
            smlal v28.4s, v3.4h, v2.h[6]
            smlal v30.4s, v3.4h, v2.h[7]

            subs x21, x21, #1
            bgt LoopDepthHalf

        BiasHalf:
            cbz x7, NoReadBiasHalf
            ld1 {v0.4s, v1.4s}, [x18], #32
            add v16.4s, v16.4s, v0.4s
            add v18.4s, v18.4s, v0.4s
            add v20.4s, v20.4s, v0.4s
            add v22.4s, v22.4s, v0.4s
            add v24.4s, v24.4s, v0.4s
            add v26.4s, v26.4s, v0.4s
            add v28.4s, v28.4s, v0.4s
            add v30.4s, v30.4s, v0.4s

        NoReadBiasHalf:
            cbnz x15, PerChannelHalf
            ld1r {v0.4s}, [x25], #4
            ld1r {v1.4s}, [x25], #4
            ld1r {v2.4s}, [x25], #4
            ld1r {v3.4s}, [x25], #4
            sub v16.4s, v16.4s, v0.4s
            sub v18.4s, v18.4s, v1.4s
            ld1r {v4.4s}, [x25], #4
            ld1r {v5.4s}, [x25], #4
            sub v20.4s, v20.4s, v2.4s
            sub v22.4s, v22.4s, v3.4s
            ld1r {v6.4s}, [x25], #4
            ld1r {v7.4s}, [x25], #4

            sub v24.4s, v24.4s, v4.4s
            sub v26.4s, v26.4s, v5.4s
            sub v28.4s, v28.4s, v6.4s
            sub v30.4s, v30.4s, v7.4s

            ld1r {v0.4s}, [x12]
            mov v1.16b, v0.16b
            ld1r {v2.4s}, [x11]
            mov v3.16b, v2.16b
            ld1r {v4.4s}, [x13]
            mov v5.16b, v4.16b

            b QuantizationHalf

        PerChannelHalf:
            mov x26, x25
            add x25, x25, #32
            ld1 {v0.4s, v1.4s}, [x26], x15
            ld1 {v2.4s, v3.4s}, [x26], x15
            ld1 {v4.4s, v5.4s}, [x26], x15
            ld1 {v6.4s, v7.4s}, [x26], x15
            sub v16.4s, v16.4s, v0.4s
            sub v18.4s, v18.4s, v2.4s
            ld1 {v0.4s, v1.4s}, [x26], x15
            ld1 {v2.4s, v3.4s}, [x26], x15
            sub v20.4s, v20.4s, v4.4s
            sub v22.4s, v22.4s, v6.4s
            ld1 {v4.4s, v5.4s}, [x26], x15
            ld1 {v6.4s, v7.4s}, [x26]
            sub v24.4s, v24.4s, v0.4s
            sub v26.4s, v26.4s, v2.4s
            sub v28.4s, v28.4s, v4.4s
            sub v30.4s, v30.4s, v6.4s

            ld1 {v0.4s, v1.4s}, [x12], #32
            ld1 {v2.4s, v3.4s}, [x11], #32
            ld1 {v4.4s, v5.4s}, [x13], #32

        QuantizationHalf:
            sqshl v16.4s, v16.4s, v0.4s
            sqshl v18.4s, v18.4s, v0.4s
            sqshl v20.4s, v20.4s, v0.4s
            sqshl v22.4s, v22.4s, v0.4s
            sqshl v24.4s, v24.4s, v0.4s
            sqshl v26.4s, v26.4s, v0.4s
            sqshl v28.4s, v28.4s, v0.4s
            sqshl v30.4s, v30.4s, v0.4s

            sqrdmulh v16.4s, v16.4s, v2.4s
            sqrdmulh v18.4s, v18.4s, v2.4s
            sqrdmulh v20.4s, v20.4s, v2.4s
            sqrdmulh v22.4s, v22.4s, v2.4s
            sqrdmulh v24.4s, v24.4s, v2.4s
            sqrdmulh v26.4s, v26.4s, v2.4s
            sqrdmulh v28.4s, v28.4s, v2.4s
            sqrdmulh v30.4s, v30.4s, v2.4s

            and v0.16b, v4.16b, v16.16b
            sshr v0.4s, v0.4s, #31
            sqadd v16.4s, v16.4s, v0.4s
            srshl v16.4s, v16.4s, v4.4s
            and v2.16b, v4.16b, v18.16b
            sshr v2.4s, v2.4s, #31
            sqadd v18.4s, v18.4s, v2.4s
            srshl v18.4s, v18.4s, v4.4s

            and v0.16b, v4.16b, v20.16b
            sshr v0.4s, v0.4s, #31
            sqadd v20.4s, v20.4s, v0.4s
            srshl v20.4s, v20.4s, v4.4s
            and v2.16b, v4.16b, v22.16b
            sshr v2.4s, v2.4s, #31
            sqadd v22.4s, v22.4s, v2.4s
            srshl v22.4s, v22.4s, v4.4s

            and v0.16b, v4.16b, v24.16b
            sshr v0.4s, v0.4s, #31
            sqadd v24.4s, v24.4s, v0.4s
            srshl v24.4s, v24.4s, v4.4s
            and v2.16b, v4.16b, v26.16b
            sshr v2.4s, v2.4s, #31
            sqadd v26.4s, v26.4s, v2.4s
            srshl v26.4s, v26.4s, v4.4s

            and v0.16b, v4.16b, v28.16b
            sshr v0.4s, v0.4s, #31
            sqadd v28.4s, v28.4s, v0.4s
            srshl v28.4s, v28.4s, v4.4s
            and v2.16b, v4.16b, v30.16b
            sshr v2.4s, v2.4s, #31
            sqadd v30.4s, v30.4s, v2.4s
            srshl v30.4s, v30.4s, v4.4s

            // zp
            dup v6.4s, w10
            add v16.4s, v16.4s, v6.4s
            add v18.4s, v18.4s, v6.4s
            add v20.4s, v20.4s, v6.4s
            add v22.4s, v22.4s, v6.4s
            add v24.4s, v24.4s, v6.4s
            add v26.4s, v26.4s, v6.4s
            add v28.4s, v28.4s, v6.4s
            add v30.4s, v30.4s, v6.4s

            // min
            dup v0.4s, w8
            smax v16.4s, v16.4s, v0.4s
            smax v18.4s, v18.4s, v0.4s
            smax v20.4s, v20.4s, v0.4s
            smax v22.4s, v22.4s, v0.4s
            smax v24.4s, v24.4s, v0.4s
            smax v26.4s, v26.4s, v0.4s
            smax v28.4s, v28.4s, v0.4s
            smax v30.4s, v30.4s, v0.4s

            // max
            dup v1.4s, w9
            smin v16.4s, v16.4s, v1.4s
            smin v18.4s, v18.4s, v1.4s
            smin v20.4s, v20.4s, v1.4s
            smin v22.4s, v22.4s, v1.4s
            smin v24.4s, v24.4s, v1.4s
            smin v26.4s, v26.4s, v1.4s
            smin v28.4s, v28.4s, v1.4s
            smin v30.4s, v30.4s, v1.4s

            sqxtn v16.4h, v16.4s
            sqxtn v0.8b, v16.8h
            sqxtn v18.4h, v18.4s
            sqxtn v1.8b, v18.8h

            sqxtn v20.4h, v20.4s
            sqxtn v2.8b, v20.8h
            sqxtn v22.4h, v22.4s
            sqxtn v3.8b, v22.8h

            sqxtn v24.4h, v24.4s
            sqxtn v4.8b, v24.8h
            sqxtn v26.4h, v26.4s
            sqxtn v5.8b, v26.8h

            sqxtn v28.4h, v28.4s
            sqxtn v6.8b, v28.8h
            sqxtn v30.4h, v30.4s
            sqxtn v7.8b, v30.8h

            b WriteStart

LoopRow4:
    mov x16, x1 // reload rhs ptr
    mov x17, x4 // reload rhs col
    mov x18, x7 // reload bias ptr
    mov x25, x6 // reload input_sum ptr
    mov x27, x2 // reload dst ptr

    LoopCol4:
        mov x19, x27 // reload dst ptr
        mov x20, x0 // reload lhs ptr
        mov x21, x5 // reload depth

        cmp x17, #4
        ble LoopDepth4StartHalf

        LoopDepth4Start:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smull v16.4s, v3.4h, v2.h[0]
            smull2 v17.4s, v3.8h, v2.h[0]
            smull v18.4s, v3.4h, v2.h[1]
            smull2 v19.4s, v3.8h, v2.h[1]
            smull v20.4s, v3.4h, v2.h[2]
            smull2 v21.4s, v3.8h, v2.h[2]
            smull v22.4s, v3.4h, v2.h[3]
            smull2 v23.4s, v3.8h, v2.h[3]

            subs x21, x21, #1
            beq Bias4

        LoopDepth4:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smlal v16.4s, v3.4h, v2.h[0]
            smlal2 v17.4s, v3.8h, v2.h[0]
            smlal v18.4s, v3.4h, v2.h[1]
            smlal2 v19.4s, v3.8h, v2.h[1]
            smlal v20.4s, v3.4h, v2.h[2]
            smlal2 v21.4s, v3.8h, v2.h[2]
            smlal v22.4s, v3.4h, v2.h[3]
            smlal2 v23.4s, v3.8h, v2.h[3]

            subs x21, x21, #1
            bgt LoopDepth4

        Bias4:
            cbz x7, NoReadBias4
            ld1 {v0.4s, v1.4s}, [x18], #32
            add v16.4s, v16.4s, v0.4s
            add v17.4s, v17.4s, v1.4s
            add v18.4s, v18.4s, v0.4s
            add v19.4s, v19.4s, v1.4s
            add v20.4s, v20.4s, v0.4s
            add v21.4s, v21.4s, v1.4s
            add v22.4s, v22.4s, v0.4s
            add v23.4s, v23.4s, v1.4s

        NoReadBias4:
            cbnz x15, PerChannel4
            ld1r {v0.4s}, [x25], #4
            ld1r {v1.4s}, [x25], #4
            ld1r {v2.4s}, [x25], #4
            ld1r {v3.4s}, [x25], #4

            sub v16.4s, v16.4s, v0.4s
            sub v17.4s, v17.4s, v0.4s
            sub v18.4s, v18.4s, v1.4s
            sub v19.4s, v19.4s, v1.4s
            sub v20.4s, v20.4s, v2.4s
            sub v21.4s, v21.4s, v2.4s
            sub v22.4s, v22.4s, v3.4s
            sub v23.4s, v23.4s, v3.4s

            ld1r {v0.4s}, [x12]
            mov v1.16b, v0.16b
            ld1r {v2.4s}, [x11]
            mov v3.16b, v2.16b
            ld1r {v4.4s}, [x13]
            mov v5.16b, v4.16b

            b Quantization4

        PerChannel4:
            mov x26, x25
            add x25, x25, #32
            ld1 {v0.4s, v1.4s}, [x26], x15
            ld1 {v2.4s, v3.4s}, [x26], x15
            ld1 {v4.4s, v5.4s}, [x26], x15
            ld1 {v6.4s, v7.4s}, [x26]
            sub v16.4s, v16.4s, v0.4s
            sub v17.4s, v17.4s, v1.4s
            sub v18.4s, v18.4s, v2.4s
            sub v19.4s, v19.4s, v3.4s
            sub v20.4s, v20.4s, v4.4s
            sub v21.4s, v21.4s, v5.4s
            sub v22.4s, v22.4s, v6.4s
            sub v23.4s, v23.4s, v7.4s

            ld1 {v0.4s, v1.4s}, [x12], #32
            ld1 {v2.4s, v3.4s}, [x11], #32
            ld1 {v4.4s, v5.4s}, [x13], #32

        Quantization4:
            sqshl v16.4s, v16.4s, v0.4s
            sqshl v17.4s, v17.4s, v1.4s
            sqshl v18.4s, v18.4s, v0.4s
            sqshl v19.4s, v19.4s, v1.4s
            sqshl v20.4s, v20.4s, v0.4s
            sqshl v21.4s, v21.4s, v1.4s
            sqshl v22.4s, v22.4s, v0.4s
            sqshl v23.4s, v23.4s, v1.4s

            sqrdmulh v16.4s, v16.4s, v2.4s
            sqrdmulh v17.4s, v17.4s, v3.4s
            sqrdmulh v18.4s, v18.4s, v2.4s
            sqrdmulh v19.4s, v19.4s, v3.4s
            sqrdmulh v20.4s, v20.4s, v2.4s
            sqrdmulh v21.4s, v21.4s, v3.4s
            sqrdmulh v22.4s, v22.4s, v2.4s
            sqrdmulh v23.4s, v23.4s, v3.4s

            and v0.16b, v4.16b, v16.16b
            sshr v0.4s, v0.4s, #31
            sqadd v16.4s, v16.4s, v0.4s
            srshl v16.4s, v16.4s, v4.4s
            and v1.16b, v5.16b, v17.16b
            sshr v1.4s, v1.4s, #31
            sqadd v17.4s, v17.4s, v1.4s
            srshl v17.4s, v17.4s, v5.4s
            and v2.16b, v4.16b, v18.16b
            sshr v2.4s, v2.4s, #31
            sqadd v18.4s, v18.4s, v2.4s
            srshl v18.4s, v18.4s, v4.4s
            and v3.16b, v5.16b, v19.16b
            sshr v3.4s, v3.4s, #31
            sqadd v19.4s, v19.4s, v3.4s
            srshl v19.4s, v19.4s, v5.4s

            and v0.16b, v4.16b, v20.16b
            sshr v0.4s, v0.4s, #31
            sqadd v20.4s, v20.4s, v0.4s
            srshl v20.4s, v20.4s, v4.4s
            and v1.16b, v5.16b, v21.16b
            sshr v1.4s, v1.4s, #31
            sqadd v21.4s, v21.4s, v1.4s
            srshl v21.4s, v21.4s, v5.4s
            and v2.16b, v4.16b, v22.16b
            sshr v2.4s, v2.4s, #31
            sqadd v22.4s, v22.4s, v2.4s
            srshl v22.4s, v22.4s, v4.4s
            and v3.16b, v5.16b, v23.16b
            sshr v3.4s, v3.4s, #31
            sqadd v23.4s, v23.4s, v3.4s
            srshl v23.4s, v23.4s, v5.4s

            // zp
            dup v6.4s, w10
            add v16.4s, v16.4s, v6.4s
            add v17.4s, v17.4s, v6.4s
            add v18.4s, v18.4s, v6.4s
            add v19.4s, v19.4s, v6.4s
            add v20.4s, v20.4s, v6.4s
            add v21.4s, v21.4s, v6.4s
            add v22.4s, v22.4s, v6.4s
            add v23.4s, v23.4s, v6.4s

            // min
            dup v0.4s, w8
            smax v16.4s, v16.4s, v0.4s
            smax v17.4s, v17.4s, v0.4s
            smax v18.4s, v18.4s, v0.4s
            smax v19.4s, v19.4s, v0.4s
            smax v20.4s, v20.4s, v0.4s
            smax v21.4s, v21.4s, v0.4s
            smax v22.4s, v22.4s, v0.4s
            smax v23.4s, v23.4s, v0.4s

            // max
            dup v1.4s, w9
            smin v16.4s, v16.4s, v1.4s
            smin v17.4s, v17.4s, v1.4s
            smin v18.4s, v18.4s, v1.4s
            smin v19.4s, v19.4s, v1.4s
            smin v20.4s, v20.4s, v1.4s
            smin v21.4s, v21.4s, v1.4s
            smin v22.4s, v22.4s, v1.4s
            smin v23.4s, v23.4s, v1.4s

            sqxtn v16.4h, v16.4s
            sqxtn2 v16.8h, v17.4s
            sqxtn v0.8b, v16.8h
            sqxtn v18.4h, v18.4s
            sqxtn2 v18.8h, v19.4s
            sqxtn v1.8b, v18.8h

            sqxtn v20.4h, v20.4s
            sqxtn2 v20.8h, v21.4s
            sqxtn v2.8b, v20.8h
            sqxtn v22.4h, v22.4s
            sqxtn2 v22.8h, v23.4s
            sqxtn v3.8b, v22.8h

            b WriteStart

        LoopDepth4StartHalf:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smull v16.4s, v3.4h, v2.h[0]
            smull v18.4s, v3.4h, v2.h[1]
            smull v20.4s, v3.4h, v2.h[2]
            smull v22.4s, v3.4h, v2.h[3]

            subs x21, x21, #1
            beq Bias4Half

        LoopDepth4Half:
            ld1 {v0.8b}, [x20], #8
            ld1 {v1.8b}, [x16], #8
            sshll v2.8h, v0.8b, #0
            sshll v3.8h, v1.8b, #0
            smlal v16.4s, v3.4h, v2.h[0]
            smlal v18.4s, v3.4h, v2.h[1]
            smlal v20.4s, v3.4h, v2.h[2]
            smlal v22.4s, v3.4h, v2.h[3]

            subs x21, x21, #1
            bgt LoopDepth4Half

        Bias4Half:
            cbz x7, NoReadBias4Half
            ld1 {v0.4s, v1.4s}, [x18], #32
            add v16.4s, v16.4s, v0.4s
            add v18.4s, v18.4s, v0.4s
            add v20.4s, v20.4s, v0.4s
            add v22.4s, v22.4s, v0.4s

        NoReadBias4Half:
            cbnz x15, PerChannel4Half
            ld1r {v0.4s}, [x25], #4
            ld1r {v1.4s}, [x25], #4
            ld1r {v2.4s}, [x25], #4
            ld1r {v3.4s}, [x25], #4

            sub v16.4s, v16.4s, v0.4s
            sub v18.4s, v18.4s, v1.4s
            sub v20.4s, v20.4s, v2.4s
            sub v22.4s, v22.4s, v3.4s

            ld1r {v0.4s}, [x12]
            mov v1.16b, v0.16b
            ld1r {v2.4s}, [x11]
            mov v3.16b, v2.16b
            ld1r {v4.4s}, [x13]
            mov v5.16b, v4.16b

            b Quantization4Half

        PerChannel4Half:
            mov x26, x25
            add x25, x25, #32
            ld1 {v0.4s, v1.4s}, [x26], x15
            ld1 {v2.4s, v3.4s}, [x26], x15
            ld1 {v4.4s, v5.4s}, [x26], x15
            ld1 {v6.4s, v7.4s}, [x26]
            sub v16.4s, v16.4s, v0.4s
            sub v18.4s, v18.4s, v2.4s
            sub v20.4s, v20.4s, v4.4s
            sub v22.4s, v22.4s, v6.4s

            ld1 {v0.4s, v1.4s}, [x12], #32
            ld1 {v2.4s, v3.4s}, [x11], #32
            ld1 {v4.4s, v5.4s}, [x13], #32

        Quantization4Half:
            sqshl v16.4s, v16.4s, v0.4s
            sqshl v18.4s, v18.4s, v0.4s
            sqshl v20.4s, v20.4s, v0.4s
            sqshl v22.4s, v22.4s, v0.4s

            sqrdmulh v16.4s, v16.4s, v2.4s
            sqrdmulh v18.4s, v18.4s, v2.4s
            sqrdmulh v20.4s, v20.4s, v2.4s
            sqrdmulh v22.4s, v22.4s, v2.4s

            and v0.16b, v4.16b, v16.16b
            sshr v0.4s, v0.4s, #31
            sqadd v16.4s, v16.4s, v0.4s
            srshl v16.4s, v16.4s, v4.4s
            and v2.16b, v4.16b, v18.16b
            sshr v2.4s, v2.4s, #31
            sqadd v18.4s, v18.4s, v2.4s
            srshl v18.4s, v18.4s, v4.4s

            and v0.16b, v4.16b, v20.16b
            sshr v0.4s, v0.4s, #31
            sqadd v20.4s, v20.4s, v0.4s
            srshl v20.4s, v20.4s, v4.4s
            and v2.16b, v4.16b, v22.16b
            sshr v2.4s, v2.4s, #31
            sqadd v22.4s, v22.4s, v2.4s
            srshl v22.4s, v22.4s, v4.4s

            // zp
            dup v6.4s, w10
            add v16.4s, v16.4s, v6.4s
            add v18.4s, v18.4s, v6.4s
            add v20.4s, v20.4s, v6.4s
            add v22.4s, v22.4s, v6.4s

            // min
            dup v0.4s, w8
            smax v16.4s, v16.4s, v0.4s
            smax v18.4s, v18.4s, v0.4s
            smax v20.4s, v20.4s, v0.4s
            smax v22.4s, v22.4s, v0.4s

            // max
            dup v1.4s, w9
            smin v16.4s, v16.4s, v1.4s
            smin v18.4s, v18.4s, v1.4s
            smin v20.4s, v20.4s, v1.4s
            smin v22.4s, v22.4s, v1.4s

            sqxtn v16.4h, v16.4s
            sqxtn v0.8b, v16.8h
            sqxtn v18.4h, v18.4s
            sqxtn v1.8b, v18.8h

            sqxtn v20.4h, v20.4s
            sqxtn v2.8b, v20.8h
            sqxtn v22.4h, v22.4s
            sqxtn v3.8b, v22.8h

        WriteStart:
            cmp x17, #1
            beq Write1
            cmp x17, #2
            beq Write2
            cmp x17, #3
            beq Write3
            cmp x17, #4
            beq Write4
            cmp x17, #5
            beq Write5
            cmp x17, #6
            beq Write6
            cmp x17, #7
            beq Write7
            b Write8

        Write1:
            add x27, x27, #1
            st1 {v0.b}[0], [x19], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.b}[0], [x19], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.b}[0], [x19], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.b}[0], [x19], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.b}[0], [x19], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.b}[0], [x19], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.b}[0], [x19], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.b}[0], [x19], x14
            b WriteEnd
        Write2:
            add x27, x27, #2
            st1 {v0.h}[0], [x19], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.h}[0], [x19], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.h}[0], [x19], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.h}[0], [x19], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.h}[0], [x19], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.h}[0], [x19], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.h}[0], [x19], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.h}[0], [x19], x14
            b WriteEnd
        Write3:
            add x27, x27, #3
            add x22, x19, #2
            st1 {v0.h}[0], [x19], x14
            st1 {v0.b}[2], [x22], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.h}[0], [x19], x14
            st1 {v1.b}[2], [x22], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.h}[0], [x19], x14
            st1 {v2.b}[2], [x22], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.h}[0], [x19], x14
            st1 {v3.b}[2], [x22], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.h}[0], [x19], x14
            st1 {v4.b}[2], [x22], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.h}[0], [x19], x14
            st1 {v5.b}[2], [x22], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.h}[0], [x19], x14
            st1 {v6.b}[2], [x22], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.h}[0], [x19], x14
            st1 {v7.b}[2], [x22], x14
            b WriteEnd
        Write4:
            add x27, x27, #4
            st1 {v0.s}[0], [x19], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.s}[0], [x19], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.s}[0], [x19], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.s}[0], [x19], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.s}[0], [x19], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.s}[0], [x19], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.s}[0], [x19], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.s}[0], [x19], x14
            b WriteEnd
        Write5:
            add x27, x27, #5
            add x22, x19, #4
            st1 {v0.s}[0], [x19], x14
            st1 {v0.b}[4], [x22], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.s}[0], [x19], x14
            st1 {v1.b}[4], [x22], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.s}[0], [x19], x14
            st1 {v2.b}[4], [x22], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.s}[0], [x19], x14
            st1 {v3.b}[4], [x22], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.s}[0], [x19], x14
            st1 {v4.b}[4], [x22], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.s}[0], [x19], x14
            st1 {v5.b}[4], [x22], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.s}[0], [x19], x14
            st1 {v6.b}[4], [x22], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.s}[0], [x19], x14
            st1 {v7.b}[4], [x22], x14
            b WriteEnd
        Write6:
            add x27, x27, #6
            add x22, x19, #4
            st1 {v0.s}[0], [x19], x14
            st1 {v0.h}[2], [x22], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.s}[0], [x19], x14
            st1 {v1.h}[2], [x22], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.s}[0], [x19], x14
            st1 {v2.h}[2], [x22], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.s}[0], [x19], x14
            st1 {v3.h}[2], [x22], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.s}[0], [x19], x14
            st1 {v4.h}[2], [x22], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.s}[0], [x19], x14
            st1 {v5.h}[2], [x22], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.s}[0], [x19], x14
            st1 {v6.h}[2], [x22], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.s}[0], [x19], x14
            st1 {v7.h}[2], [x22], x14
            b WriteEnd
        Write7:
            add x27, x27, #7
            add x22, x19, #4
            add x23, x19, #6
            st1 {v0.s}[0], [x19], x14
            st1 {v0.h}[2], [x22], x14
            st1 {v0.b}[6], [x23], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.s}[0], [x19], x14
            st1 {v1.h}[2], [x22], x14
            st1 {v1.b}[6], [x23], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.s}[0], [x19], x14
            st1 {v2.h}[2], [x22], x14
            st1 {v2.b}[6], [x23], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.s}[0], [x19], x14
            st1 {v3.h}[2], [x22], x14
            st1 {v3.b}[6], [x23], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.s}[0], [x19], x14
            st1 {v4.h}[2], [x22], x14
            st1 {v4.b}[6], [x23], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.s}[0], [x19], x14
            st1 {v5.h}[2], [x22], x14
            st1 {v5.b}[6], [x23], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.s}[0], [x19], x14
            st1 {v6.h}[2], [x22], x14
            st1 {v6.b}[6], [x23], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.s}[0], [x19], x14
            st1 {v7.h}[2], [x22], x14
            st1 {v7.b}[6], [x23], x14
            b WriteEnd
        Write8:
            add x27, x27, #8
            st1 {v0.8b}, [x19], x14
            cmp x3, #1
            beq WriteEnd
            st1 {v1.8b}, [x19], x14
            cmp x3, #2
            beq WriteEnd
            st1 {v2.8b}, [x19], x14
            cmp x3, #3
            beq WriteEnd
            st1 {v3.8b}, [x19], x14
            cmp x3, #4
            beq WriteEnd
            st1 {v4.8b}, [x19], x14
            cmp x3, #5
            beq WriteEnd
            st1 {v5.8b}, [x19], x14
            cmp x3, #6
            beq WriteEnd
            st1 {v6.8b}, [x19], x14
            cmp x3, #7
            beq WriteEnd
            st1 {v7.8b}, [x19], x14	

    WriteEnd:
        subs x17, x17, #8
        ble LoopColEnd
        cbnz x15, NoResetSum
        mov x25, x6
    NoResetSum:
        cmp x3, #4
        ble LoopCol4
        b LoopCol

LoopColEnd:
    subs x3, x3, #8
    ble LoopRowEnd
    ldr x11, [sp, #24]
    ldr x12, [sp, #32]
    ldr x13, [sp, #40]
    cbz x15, PerLayerStep
    add x6, x6, x28
    b NoStep
PerLayerStep:
    add x6, x6, #32
NoStep:
    add x0, x0, x23
    add x2, x2, x24
    b LoopRowStart

LoopRowEnd:
  sub sp, sp, #80
  ldp x19, x20, [sp], #16
  ldp x21, x22, [sp], #16
  ldp x23, x24, [sp], #16
  ldp x25, x26, [sp], #16
  ldp x27, x28, [sp], #16
  ret
#endif
