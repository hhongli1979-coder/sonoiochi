/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FFTS_FFTS_PLUS_UTILS_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FFTS_FFTS_PLUS_UTILS_H_

#include "runtime/rt.h"
#include "plugin/device/ascend/hal/device/ge_runtime/task_info.h"

namespace mindspore {
namespace kernel {
extern void DumpFftsPlusTaskInfo(const rtFftsPlusTaskInfo_t &task);
extern void DumpFftsPlusTaskInfo(const ge::model_runner::FftsPlusTaskInfo &task_info);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FFTS_FFTS_PLUS_UTILS_H_
