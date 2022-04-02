/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

asm_function RowMajor2Col4Major
//void RowMajor2Col4Major(const float *src_ptr, float *dst_ptr, int row, int col)
//x0:src_ptr, x1:dst_ptr, x2:row, x3:col

mul x12, x2, x3
cmp x12, #0
beq End

mov x12, #4
mul x12, x2, x12

mov x5, #16
sub x10, x2, x3
mul x10, x5, x10

mov x6, #4
sub x9, x2, x3
mul x9, x6, x9


Row4:
cmp x2, #3
ble Row3

Row4Loop:
add x5, x0, x12
add x6, x12, x5
add x7, x12, x6
mov x8, x3
cmp x8, #3
ble Row4Res
Row4LoopBlock:
ld1 {v0.4s}, [x0], #16
ld1 {v1.4s}, [x5], #16
ld1 {v2.4s}, [x6], #16
ld1 {v3.4s}, [x7], #16

st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
sub x8, x8, #4
cmp x8, #4
bge Row4LoopBlock

Row4Res:
cmp x8, #0
beq Row4End
Row4ResBlock:
ld1 {v0.s}[0], [x0], #4
ld1 {v0.s}[1], [x5], #4
ld1 {v0.s}[2], [x6], #4
ld1 {v0.s}[3], [x7], #4

st1 {v0.4s}, [x1], #16

subs x8, x8, #1
bne Row4ResBlock
Row4End:
sub x2, x2, #4
add x0, x7, x9
cmp x2, #4
add x1, x10, x1
bge Row4Loop



Row3:
cmp x2, #2
ble Row2
add x5, x0, x12
add x6, x12, x5
mov x8, x3
cmp x8, #3
ble Row3Res
Row3Loop:
ld1 {v0.4s}, [x0], #16
ld1 {v1.4s}, [x5], #16
ld1 {v2.4s}, [x6], #16
movi v3.4s, #0
st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
sub x8, x8, #4
cmp x8, #4
bge Row3Loop

cmp x8, #0
beq Row3End
Row3Res:
movi v0.4s, #0
ld1 {v0.s}[0], [x0], #4
ld1 {v0.s}[1], [x5], #4
ld1 {v0.s}[2], [x6], #4
st1 {v0.4s}, [x1], #16
subs x8, x8, #1
bne Row3Res

Row3End:
sub x2, x2, #3



Row2:
cmp x2, #1
ble Row1
add x5, x0, x12
mov x8, x3
cmp x8, #3
ble Row2Res
Row2Loop:
ld1 {v0.4s}, [x0], #16
movi v2.4s, #0
ld1 {v1.4s}, [x5], #16
movi v3.4s, #0
st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
sub x8, x8, #4
cmp x8, #4
bge Row2Loop

cmp x8, #0
beq Row2End
Row2Res:
movi v0.4s, #0
ld1 {v0.s}[0], [x0], #4
ld1 {v0.s}[1], [x5], #4
st1 {v0.4s}, [x1], #16
subs x8, x8, #1
bne Row2Res

Row2End:
sub x2, x2, #2



Row1:
cmp x2, #0
beq End
mov x8, x3
cmp x8, #3
ble Row1Res
Row1Loop:
ld1 {v0.4s}, [x0], #16
movi v1.4s, #0
movi v2.4s, #0
movi v3.4s, #0
st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
sub x8, x8, #4
cmp x8, #4
bge Row1Loop

cmp x8, #0
beq End
Row1Res:
movi v0.4s, #0
ld1 {v0.s}[0], [x0], #4
st1 {v0.4s}, [x1], #16
subs x8, x8, #1
bne Row1Res

End:
ret
#endif
