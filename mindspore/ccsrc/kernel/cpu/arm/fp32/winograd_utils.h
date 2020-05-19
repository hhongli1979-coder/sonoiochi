/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H
#define MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H

namespace mindspore::kernel {
static inline void SelectUnit(int channel_in, int channel_out, int kernel_h) {};

static inline void TransformMatrixGenerator(float* matrix, int m, int k) {};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_WINOGRAD_UTILS_H
