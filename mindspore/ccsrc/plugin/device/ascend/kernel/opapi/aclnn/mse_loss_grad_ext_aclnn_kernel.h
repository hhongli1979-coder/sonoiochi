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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_MSE_LOSS_GRAD_EXT_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_MSE_LOSS_GRAD_EXT_ACLNN_KERNEL_MOD_H_
#include <vector>
#include <utility>
#include "ops/base_operator.h"
#include "plugin/device/ascend/kernel/opapi/aclnn_kernel_mod.h"
#include "transform/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {
using TensorParams = transform::TensorParams;

class MSELossGradExtAclnnKernelMod : public AclnnKernelMod {
 public:
  MSELossGradExtAclnnKernelMod() : AclnnKernelMod("aclnnMseLossBackward") {}
  ~MSELossGradExtAclnnKernelMod() = default;

  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()

  void SetWorkspaceForExpand(const KernelTensor *input, const std::vector<int64_t> &expand_shape,
                             const KernelTensor *output, size_t order) {
    expand_hash_ids_[order] = transform::CalcOpApiHash(expand_name_, input, expand_shape, output);
    const auto &expand_hash_id = expand_hash_ids_[order];
    if (cache_hash_.count(expand_hash_id) == 0) {
      const bool use_huge_pages = false;
      auto return_value = GEN_EXECUTOR_CUST(expand_name_, use_huge_pages, input, expand_shape, output);
      UpdateExpandWorkspace(std::get<kWsSizeIndex>(return_value), false, order, order);
    } else {
      auto return_value = GEN_EXECUTOR_BOOST(expand_name_, expand_hash_id, input, expand_shape, output);
      UpdateExpandWorkspace(std::get<kWsSizeIndex>(return_value), true, std::get<kHashIdIndex>(return_value), order);
    }
  }

  inline void UpdateExpandWorkspace(uint64_t ws_size, bool boost, uint64_t new_hash_id = 0, size_t order = 0) {
    expand_ws_sizes_[order] = ws_size;
    if (ws_size != 0) {
      workspace_size_list_.emplace_back(ws_size);
      ws_count_ += 1;
    }

    if (boost) {
      expand_hash_ids_[order] = new_hash_id;
    }
  }

  void SetExpand(KernelTensor &input, const std::vector<KernelTensor *> &inputs, const size_t &input_index,
                 const std::vector<int64_t> &broadcast_shape);

  const std::string expand_name_{"aclnnExpand"};
  size_t expand_count_{0};
  size_t ws_count_{0};
  std::vector<uint64_t> expand_ws_sizes_{0, 0};
  std::vector<uint64_t> expand_hash_ids_{0, 0};
  std::vector<size_t> expand_indices_{};
  std::vector<int64_t> broadcast_shape_{};

  KernelTensor input_expand_;
  KernelTensor target_expand_;

  int64_t reduction_value_;
};

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_MSE_LOSS_GRAD_EXT_ACLNN_KERNEL_MOD_H_
