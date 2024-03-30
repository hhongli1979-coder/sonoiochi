/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef KERNEL_CAST_FP16_H_
#define KERNEL_CAST_FP16_H_

#ifdef __cplusplus
extern "C" {
#endif

#include "type.h"

void CastFp32ToFp16(const float32_t *in0, float16_t *out, int size);
void CastFp16ToFp32(const float16_t *in0, float32_t *out, int size);

#ifdef __cplusplus
}
#endif

#endif  //  KERNEL_CAST_FP16_H_
