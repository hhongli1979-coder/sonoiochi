
#ifdef __aarch64__

#include "common/MSAsmGlobal.h"

.text
.align 5

asm_function MSGemmint8to32_8x4_Uinit_optimized

//void MSGemmint8to32_8x4(int32_t* dst, const int8_t* src, const int8_t* weight, size_t src_depth_quad,
//                        size_t dst_step, size_t dst_depth_quad, const int32_t* inputSummer)


//Auto
//x0: dst, x1:src, x2:weight, x3:src_depth_quad

//x4:dst_step, x5:dst_depth_quad, x6: inputSummer


sub sp, sp, #128
st1 {v8.16b, v9.16b, v10.16b, v11.16b}, [sp], #64
st1 {v12.16b, v13.16b, v14.16b, v15.16b}, [sp], #64

mov x12, #16
mul x12, x12, x3

LoopDz:
mov x8, x1
mov x9, x3
mov x11, x6

prfm pldl1keep, [x11]
prfm pldl1keep, [x2]
prfm pldl1keep, [x8]

dup v6.4s, wzr
dup v7.4s, wzr
dup v8.4s, wzr
dup v9.4s, wzr
dup v10.4s, wzr
dup v11.4s, wzr
dup v12.4s, wzr
dup v13.4s, wzr
dup v14.4s, wzr
dup v15.4s, wzr
dup v16.4s, wzr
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


//load input summer
ld1 {v30.4s}, [x11], #16

LoopSz:
  ld1 {v31.16b}, [x2], #16 //load weight
  ld1 {v0.16b, v1.16b}, [x8], #32
  sdot v6.4s, v31.16b, v0.4b[0]
  sdot v7.4s, v31.16b, v0.4b[1]
#  prfm pldl1keep, [x8]
  sdot v8.4s, v31.16b, v0.4b[2]
  sdot v9.4s, v31.16b, v0.4b[3]
  ld1 {v2.16b, v3.16b}, [x8], #32
  sdot v10.4s, v31.16b, v1.4b[0]
  sdot v11.4s, v31.16b, v1.4b[1]
#  prfm pldl1keep, [x8]
  sdot v12.4s, v31.16b, v1.4b[2]
  sdot v13.4s, v31.16b, v1.4b[3]
  ld1 {v4.16b, v5.16b}, [x8], #32
  sdot v14.4s, v31.16b, v2.4b[0]
  sdot v15.4s, v31.16b, v2.4b[1]
  sdot v16.4s, v31.16b, v2.4b[2]
  sdot v17.4s, v31.16b, v2.4b[3]

  sdot v18.4s, v31.16b, v3.4b[0]
  sdot v19.4s, v31.16b, v3.4b[1]
  sdot v20.4s, v31.16b, v3.4b[2]
  sdot v21.4s, v31.16b, v3.4b[3]

  sdot v22.4s, v31.16b, v4.4b[0]
  sdot v23.4s, v31.16b, v4.4b[1]
  sdot v24.4s, v31.16b, v4.4b[2]
  sdot v25.4s, v31.16b, v4.4b[3]

  prfm pldl1keep, [x2]
  prfm pldl1keep, [x8]

  sdot v26.4s, v31.16b, v5.4b[0]
  sdot v27.4s, v31.16b, v5.4b[1]
  sdot v28.4s, v31.16b, v5.4b[2]
  sdot v29.4s, v31.16b, v5.4b[3]

  subs x9, x9, #1
  bne LoopSz

LoopSzEnd:
mov x10, x0


dup v0.4s, v30.s[0]
dup v1.4s, v30.s[1]
dup v2.4s, v30.s[2]
dup v3.4s, v30.s[3]
prfm pldl1keep, [x11]
prfm pstl1strm, [x0]
sub v6.4s, v6.4s, v0.4s
sub v7.4s, v7.4s, v1.4s
sub v8.4s, v8.4s, v2.4s
sub v9.4s, v9.4s, v3.4s


ld1 {v30.4s}, [x11], #16
st1 {v6.4s, v7.4s}, [x0], #32

dup v0.4s, v30.s[0]
dup v1.4s, v30.s[1]
dup v2.4s, v30.s[2]
dup v3.4s, v30.s[3]
prfm pldl1keep, [x11]
prfm pstl1strm, [x0]
sub v10.4s, v10.4s, v0.4s
sub v11.4s, v11.4s, v1.4s
sub v12.4s, v12.4s, v2.4s
sub v13.4s, v13.4s, v3.4s

ld1 {v30.4s}, [x11], #16
st1 {v8.4s, v9.4s}, [x0], #32

dup v0.4s, v30.s[0]
dup v1.4s, v30.s[1]
dup v2.4s, v30.s[2]
dup v3.4s, v30.s[3]
prfm pldl1keep, [x11]
prfm pstl1strm, [x0]
sub v14.4s, v14.4s, v0.4s
sub v15.4s, v15.4s, v1.4s
sub v16.4s, v16.4s, v2.4s
sub v17.4s, v17.4s, v3.4s

ld1 {v30.4s}, [x11], #16
st1 {v10.4s, v11.4s, v12.4s, v13.4s}, [x0], #64

dup v0.4s, v30.s[0]
dup v1.4s, v30.s[1]
dup v2.4s, v30.s[2]
dup v3.4s, v30.s[3]
prfm pldl1keep, [x11]
prfm pstl1strm, [x0]
sub v18.4s, v18.4s, v0.4s
sub v19.4s, v19.4s, v1.4s
sub v20.4s, v20.4s, v2.4s
sub v21.4s, v21.4s, v3.4s

ld1 {v30.4s}, [x11], #16
st1 {v14.4s, v15.4s, v16.4s, v17.4s}, [x0], #64

dup v0.4s, v30.s[0]
dup v1.4s, v30.s[1]
dup v2.4s, v30.s[2]
dup v3.4s, v30.s[3]
prfm pldl1keep, [x11]
prfm pstl1strm, [x0]
sub v22.4s, v22.4s, v0.4s
sub v23.4s, v23.4s, v1.4s
sub v24.4s, v24.4s, v2.4s
sub v25.4s, v25.4s, v3.4s

ld1 {v30.4s}, [x11], #16
st1 {v18.4s, v19.4s, v20.4s, v21.4s}, [x0], #64

dup v0.4s, v30.s[0]
dup v1.4s, v30.s[1]
prfm pstl1strm, [x0]
dup v2.4s, v30.s[2]
dup v3.4s, v30.s[3]

st1 {v22.4s, v23.4s, v24.4s, v25.4s}, [x0], #64

sub v26.4s, v26.4s, v0.4s
sub v27.4s, v27.4s, v1.4s
prfm pstl1strm, [x0]
sub v28.4s, v28.4s, v2.4s
sub v29.4s, v29.4s, v3.4s

st1 {v26.4s, v27.4s, v28.4s, v29.4s}, [x0], #64

subs x5, x5, #1
add x0, x10, x4

bne LoopDz
sub sp, sp, #128
ld1 {v8.16b, v9.16b, v10.16b, v11.16b}, [sp], #64
ld1 {v12.16b, v13.16b, v14.16b, v15.16b}, [sp], #64

ret
#endif
