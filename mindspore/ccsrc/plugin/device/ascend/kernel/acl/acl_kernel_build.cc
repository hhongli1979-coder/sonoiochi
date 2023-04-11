/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/acl/acl_kernel_build.h"

#include <vector>
#include <string>
#include <unordered_set>
#include "ir/dtype.h"
#include "include/common/utils/anfalgo.h"
#include "kernel/common_utils.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "plugin/device/ascend/kernel/acl/acl_kernel_mod.h"

namespace mindspore {
namespace kernel {
namespace {
void SetIOSize(const std::shared_ptr<AnfNode> &anf_node, const AclKernelModPtr &kernel_mod_ptr) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(kernel_mod_ptr);
  auto build_info = AnfAlgo::GetSelectKernelBuildInfo(anf_node);
  std::vector<size_t> input_size_list;
  std::vector<size_t> output_size_list;

  size_t input_num = common::AnfAlgo::GetInputTensorNum(anf_node);
  for (size_t i = 0; i < input_num; ++i) {
    auto [input_node, idx] = common::AnfAlgo::GetPrevNodeOutput(anf_node, i);
    auto input_type = AnfAlgo::GetOutputDeviceDataType(input_node, idx);
    auto input_shape = AnfAlgo::GetOutputDeviceShape(input_node, idx);
    auto type_size = GetTypeByte(TypeIdToType(input_type));
    (void)input_size_list.emplace_back((type_size * SizeOf(input_shape)));
  }
  kernel_mod_ptr->SetInputSizeList(input_size_list);

  size_t output_num = AnfAlgo::GetOutputTensorNum(anf_node);
  for (size_t i = 0; i < output_num; ++i) {
    auto output_type = AnfAlgo::GetOutputDeviceDataType(anf_node, i);
    auto output_shape = AnfAlgo::GetOutputDeviceShape(anf_node, i);
    auto type_size = GetTypeByte(TypeIdToType(output_type));
    (void)output_size_list.emplace_back((type_size * SizeOf(output_shape)));
  }
  kernel_mod_ptr->SetOutputSizeList(output_size_list);
}
}  // namespace

KernelModPtr AclOpBuild(const std::shared_ptr<AnfNode> &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  auto kernel_mod_ptr = std::make_shared<AclKernelMod>(anf_node);
  MS_EXCEPTION_IF_NULL(kernel_mod_ptr);
  SetIOSize(anf_node, kernel_mod_ptr);
  return kernel_mod_ptr;
}
}  // namespace kernel
}  // namespace mindspore
