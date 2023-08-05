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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_GE_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_GE_KERNEL_MOD_H_
#include <string>
#include <vector>
#include <memory>
#include <map>
#include "plugin/device/ascend/kernel/ascend_kernel_mod.h"

namespace mindspore {
namespace kernel {
class GeKernelMod : public AscendKernelMod {
 public:
  explicit GeKernelMod(const AnfNodePtr &anf_node_ptr);
  ~GeKernelMod() = default;
  void Init(const AnfNodePtr &anf_node_ptr);
  int Resize(
    const std::vector<KernelTensorPtr> &inputs, const std::vector<KernelTensorPtr> &outputs,
    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost = std::map<uint32_t, tensor::TensorPtr>()) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  std::vector<TaskInfoPtr> GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                   const std::vector<AddressPtr> &, uint32_t) override;

 private:
  std::string graph_name_;
  std::vector<ShapeVector> inputs_shape_;
  std::vector<ShapeVector> outputs_shape_;
  std::vector<TypeId> inputs_type_;
  std::vector<TypeId> outputs_type_;
};

using GeKernelModPtr = std::shared_ptr<GeKernelMod>;
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_GE_KERNEL_MOD_H_
