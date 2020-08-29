
#ifdef __aarch64__
    .text
    .align 5
    .global AddElements
#ifndef __APPLE__
    .type AddElements, %function
#endif



//void AddElements(float *input0, float *input1, float *output, int block_c4, int block_mod)

//Auto: x0:input0, x1: input1, x2:output, x3: block_c4, x4: block_mod

AddElements:

cmp x3, #0
beq AddLeftDatas

LoopAdd:
ld1 {v0.4s}, [x0], #16
ld1 {v1.4s}, [x1], #16
fadd v2.4s,  v0.4s, v1.4s
st1 {v2.4s}, [x2], #16

sub x3, x3, #4
cmp x3, #0
bgt LoopAdd

AddLeftDatas:
cmp x4, #0
beq AddElementsEnd

LoopModDatas:
ldr x11, [x0], #4
ldr x12, [x1], #4
add x12, x11, x12
str x12, [x2], #4
sub x4, x4, #1
cmp x4, #0
bgt LoopModDatas

AddElementsEnd:

ret
#endif
