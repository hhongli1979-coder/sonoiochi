/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

asm_function UnPackC4Uint
//void UnPackC4Uint(const void *src, void *dst, size_t plane, size_t channel);
// x0:src
// x1:dst
// x2:plane
// x3:channel

mul x12, x2, x3
cmp x12, #0
beq End

mov x12, #4
mul x12, x2, x12

mov x10, #0
mov x9, #0

DownL4:
cmp x3, #3
ble Plane3

Plane4:
add x5, x1, x12
add x6, x12, x5
add x7, x12, x6
mov x8, x2
cmp x8, #3
ble Plane4Res
Plane4Loop:
ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
st1 {v0.4s}, [x1], #16
st1 {v1.4s}, [x5], #16
st1 {v2.4s}, [x6], #16
st1 {v3.4s}, [x7], #16
sub x8, x8, #4
cmp x8, #4
bge Plane4Loop

Plane4Res:
cmp x8, #0
beq Plane4ResEnd
Plane4ResLoop:
ld1 {v0.4s}, [x0], #16
st1 {v0.s}[0], [x1], #4
st1 {v0.s}[1], [x5], #4
st1 {v0.s}[2], [x6], #4
st1 {v0.s}[3], [x7], #4
subs x8, x8, #1
bne Plane4ResLoop
Plane4ResEnd:
sub x3, x3, #4
add x1, x7, x10
cmp x3, #4
add x0, x9, x0
bge Plane4

Plane3:
cmp x3, #2
ble Plane2
add x5, x1, x12
add x6, x12, x5
mov x8, x2
cmp x8, #3
ble Plane3Res
Plane3Loop:
ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
st1 {v0.4s}, [x1], #16
st1 {v1.4s}, [x5], #16
st1 {v2.4s}, [x6], #16
sub x8, x8, #4
cmp x8, #4
bge Plane3Loop

cmp x8, #0
beq Plane3End
Plane3Res:
ld1 {v0.4s}, [x0], #16
st1 {v0.s}[0], [x1], #4
st1 {v0.s}[1], [x5], #4
st1 {v0.s}[2], [x6], #4
subs x8, x8, #1
bne Plane3Res

Plane3End:
sub x3, x3, #3

Plane2:
cmp x3, #1
ble Plane1
add x5, x1, x12
mov x8, x2
cmp x8, #3
ble Plane2Res
Plane2Loop:
ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
st1 {v0.4s}, [x1], #16
st1 {v1.4s}, [x5], #16

sub x8, x8, #4
cmp x8, #4
bge Plane2Loop

cmp x8, #0
beq Plane2End
Plane2Res:
ld1 {v0.4s}, [x0], #16
st1 {v0.s}[0], [x1], #4
st1 {v0.s}[1], [x5], #4
subs x8, x8, #1
bne Plane2Res

Plane2End:
sub x3, x3, #2

Plane1:
cmp x3, #0
beq End
mov x8, x2
cmp x8, #3
ble Plane1Res
Plane1Loop:
ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
st1 {v0.4s}, [x1], #16
sub x8, x8, #4
cmp x8, #4
bge Plane1Loop

cmp x8, #0
beq End
Plane1Res:
movi v0.4s, #0
ld1 {v0.4s}, [x0], #16
st1 {v0.s}[0], [x1], #4
subs x8, x8, #1
bne Plane1Res

End:
#endif
