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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RING_ATTENTION_UPDATE_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RING_ATTENTION_UPDATE_ACLNN_KERNEL_MOD_H_
#include <vector>
#include <utility>
#include <string>
#include "kernel/ascend/opapi/aclnn_kernel_mod.h"
#include "plugin/device/ascend/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {

class RingAttentionUpdateAscend : public AclnnKernelMod {
 public:
  RingAttentionUpdateAscend() : AclnnKernelMod(std::move("aclnnRingAttentionUpdate")) {}
  ~RingAttentionUpdateAscend() = default;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

 private:
  std::vector<int64_t> TensorToVector(const std::string &tensor_name, KernelTensor *const tensor_ptr);
  DEFINE_GET_WORKSPACE_FOR_RESIZE()

 protected:
  bool CheckSeqList(const std::vector<int64_t> &seq_list, const ShapeVector &t_shape) {
    if (t_shape.empty()) {
      return false;
    }
    bool is_increased = true;
    auto num = seq_list.size();
    for (size_t i = 1; i < num; ++i) {
      if (seq_list[i] < seq_list[i - 1]) {
        is_increased = false;
        break;
      }
    }
    return is_increased && seq_list[num - 1] == t_shape[0] && seq_list[0] == 0;
  }
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_RING_ATTENTION_UPDATE_ACLNN_KERNEL_MOD_H_
