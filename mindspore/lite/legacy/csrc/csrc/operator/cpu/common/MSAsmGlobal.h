/*
* Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
* Description: AsmGlobal
* Author: mslite
* Create: 2019-12-06
*/

#ifndef MSAsmGlobal_h
#define MSAsmGlobal_h
.macro asm_function fname
#ifdef __APPLE__
.globl _\fname
_\fname:
#else
.global \fname
#ifdef __ELF__
.hidden \fname
.type \fname, %function
#endif
\fname:
#endif
.endm


#endif /* MSAsmGlobal_h */
