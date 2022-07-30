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
#if defined(ENABLE_ARM64) && defined(SERVER_INFERENCE) && !defined(__APPLE__)
#include "nnacl/assembly/arm64/headers/arithmetic_fp32.in"

.text
.align 5

RegOpWithoutAct MulKNK1NoAct,     ARITHMETIC_KXN_KX1, fmul
RegOpWithoutAct MulKN1NNoAct,     ARITHMETIC_KXN_1XN, fmul
RegOpWithoutAct MulK11NNoAct,     ARITHMETIC_KX1_1XN, fmul
RegOpWithRelu   MulKNK1WithRelu,  ARITHMETIC_KXN_KX1, fmul
RegOpWithRelu   MulKN1NWithRelu,  ARITHMETIC_KXN_1XN, fmul
RegOpWithRelu   MulK11NWithRelu,  ARITHMETIC_KX1_1XN, fmul
RegOpWithRelu6  MulKNK1WithRelu6, ARITHMETIC_KXN_KX1, fmul
RegOpWithRelu6  MulKN1NWithRelu6, ARITHMETIC_KXN_1XN, fmul
RegOpWithRelu6  MulK11NWithRelu6, ARITHMETIC_KX1_1XN, fmul

RegOpWithoutActInt MulKNK1NoActInt,     ARITHMETIC_KXN_KX1, mul
RegOpWithoutActInt MulKN1NNoActInt,     ARITHMETIC_KXN_1XN, mul
RegOpWithoutActInt MulK11NNoActInt,     ARITHMETIC_KX1_1XN, mul
RegOpWithReluInt   MulKNK1WithReluInt,  ARITHMETIC_KXN_KX1, mul
RegOpWithReluInt   MulKN1NWithReluInt,  ARITHMETIC_KXN_1XN, mul
RegOpWithReluInt   MulK11NWithReluInt,  ARITHMETIC_KX1_1XN, mul
RegOpWithRelu6Int  MulKNK1WithRelu6Int, ARITHMETIC_KXN_KX1, mul
RegOpWithRelu6Int  MulKN1NWithRelu6Int, ARITHMETIC_KXN_1XN, mul
RegOpWithRelu6Int  MulK11NWithRelu6Int, ARITHMETIC_KX1_1XN, mul

#endif
