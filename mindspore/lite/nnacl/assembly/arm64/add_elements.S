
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
ld1 {v11.s}[0], [x0], #4
ld1 {v12.s}[0], [x1], #4
fadd v13.4s, v11.4s, v12.4s
st1 {v13.s}[0], [x2], #4
subs x4, x4, #1
bgt LoopModDatas
AddElementsEnd:

ret
#endif
