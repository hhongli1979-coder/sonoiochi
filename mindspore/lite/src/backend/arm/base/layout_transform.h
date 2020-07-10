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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_LAYOUT_TRANSFORM_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_LAYOUT_TRANSFORM_H_

#ifdef ENABLE_FP16
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/pack.h"

namespace mindspore::kernel {
enum FormatConvertOption {
  NHWCToNCHW = 0,
  NHWCToNC4HW4,
  NHWCToNC8HW8,
  NHWCToNC16HW16,
  NC4HW4ToNHWC,
  NC8HW8ToNHWC,
  NC16HW16ToNHWC,
  NCHWToNHWC,
  NCHWToNC4HW4,
  NCHWToNC8HW8,
  NCHWToNC16HW16,
  NC4HW4ToNCHW,
  NC8HW8ToNCHW,
  NC16HW16ToNCHW,
  NC4HW4ToNC8HW8,
  NC4HW4ToNC16HW16,
  NC8HW8ToNC4HW4,
  NC16HW16ToNC4HW4,
  NC8HW8ToNC16HW16,
  NC16HW16ToNC8HW8,
  OPTION_UNKNOWN = 99
};

#ifdef ENABLE_FP16
void LayoutTransformFp16(FormatConvertOption option, const float16_t *src, float16_t *dst, int batch, int plane,
                         int channel);
#endif

void LayoutTransformFp32(FormatConvertOption option, const float *src, float *dst, int batch, int plane, int channel);

void LayoutTransformInt8(FormatConvertOption option, const int8_t *src, int8_t *dst, int batch, int plane, int channel);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_LAYOUT_TRANSFORM_H_