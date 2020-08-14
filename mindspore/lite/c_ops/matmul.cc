/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "matmul.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
bool MatMul::GetTransposeA() const { return this->primitive->value.AsMatMul()->transposeA; }
bool MatMul::GetTransposeB() const { return this->primitive->value.AsMatMul()->transposeB; }

void MatMul::SetTransposeA(bool transpose_a) { this->primitive->value.AsMatMul()->transposeA = transpose_a; }
void MatMul::SetTransposeB(bool transpose_b) { this->primitive->value.AsMatMul()->transposeB = transpose_b; }

#else

bool MatMul::GetTransposeA() const { return this->primitive->value_as_MatMul()->transposeA(); }
bool MatMul::GetTransposeB() const { return this->primitive->value_as_MatMul()->transposeB(); }

void MatMul::SetTransposeA(bool transpose_a) {}
void MatMul::SetTransposeB(bool transpose_b) {}
#endif
}  // namespace mindspore
