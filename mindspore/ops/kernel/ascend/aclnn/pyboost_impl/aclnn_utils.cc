/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h"
#include <thread>
#include <future>
#include "kernel/ascend/acl_ir/op_api_util.h"
#include "include/runtime/pipeline/pipeline.h"
namespace mindspore {
namespace kernel {
namespace pyboost {
int8_t GetCubeMathType(bool use_hf32) { return device::ascend::OpApiUtil::GetCubeMathType(use_hf32); }
bool IsAllowMatmulHF32() { return device::ascend::OpApiUtil::IsAllowMatmulHF32(); }
bool IsAllowConvHF32() { return device::ascend::OpApiUtil::IsAllowConvHF32(); }
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
