/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_COMMON_UTILS_H_
#define PREDICT_COMMON_UTILS_H_

#include <stdint.h>
#include <stdlib.h>

namespace mindspore {
namespace predict_c {
const int USEC = 1000000;
const int MSEC = 1000;


int16_t Float32ToShort(float srcValue);

float ShortToFloat32(int16_t srcValue);

void ShortToFloat32(const int16_t *srcdata, float *dstdata, size_t elementSize);

void Float32ToShort(const float *srcdata, int16_t *dstdata, size_t elementSize);

#if defined(__arm__) || defined(__aarch64__)
uint32_t getHwCap(int hwcap_type);
#endif


}  // namespace predict
}  // namespace mindspore

#endif  // PREDICT_COMMON_UTILS_H_
