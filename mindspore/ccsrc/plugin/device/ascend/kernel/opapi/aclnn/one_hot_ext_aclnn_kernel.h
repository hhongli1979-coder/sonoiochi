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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_ONE_HOT_EXT_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_ONE_HOT_EXT_ACLNN_KERNEL_MOD_H_

#include <memory>
#include <vector>
#include <utility>
#include "plugin/device/ascend/kernel/opapi/aclnn_kernel_mod.h"

namespace mindspore {
namespace kernel {

class OneHotExtAscend : public AclnnKernelMod {
 public:
  OneHotExtAscend() : AclnnKernelMod(std::move("aclnnOneHot")) {}

  ~OneHotExtAscend() = default;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()

  int64_t depth_;
  int64_t axis_;

  static constexpr size_t kWsSizeIndex = 0;
  static constexpr size_t kHashIdIndex = 3;

  void SetWorkspaceForMax(const KernelTensor *input) {
    zero_hash_id_ = transform::CalcOpApiHash(aclnn_name_str_, input);
    if (cache_hash_.count(zero_hash_id_) == 0) {
      const bool use_huge_pages = false;
      auto return_value = GEN_EXECUTOR_CUST(aclnn_name_str_, use_huge_pages, input);
      UpdateMaxWorkspace(std::get<kWsSizeIndex>(return_value), false);
    } else {
      auto return_value = GEN_EXECUTOR_BOOST(aclnn_name_str_, zero_hash_id_, input);
      UpdateMaxWorkspace(std::get<kWsSizeIndex>(return_value), true, std::get<kHashIdIndex>(return_value));
    }
  }

  inline void UpdateMaxWorkspace(uint64_t ws_size, bool boost, uint64_t new_hash_id = 0) {
    zero_ws_size_ = ws_size;
    if (zero_ws_size_ != 0) {
      workspace_size_list_.emplace_back(ws_size);
    }

    if (boost) {
      zero_hash_id_ = new_hash_id;
    }
  }

  const std::string aclnn_name_str_{"aclnnMax"};
  bool zero_ws_size_{0};
  uint64_t zero_hash_id_{0};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_ONE_HOT_EXT_ACLNN_KERNEL_MOD_H_
