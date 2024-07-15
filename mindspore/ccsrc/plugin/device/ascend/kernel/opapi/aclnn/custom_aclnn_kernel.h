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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_CUSTOM_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_CUSTOM_ACLNN_KERNEL_MOD_H_
#include <vector>
#include <string>
#include <utility>
#include <memory>
#include "ops/base_operator.h"
#include "plugin/device/ascend/kernel/opapi/aclnn_kernel_mod.h"
#include "transform/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {


template <size_t N>
class CustomAclnnKernelMod : public AclnnKernelMod {
 public:
  explicit CustomAclnnKernelMod(std::string op_type) : AclnnKernelMod(std::move(op_type)) {}
  ~CustomAclnnKernelMod() = default;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                        const std::vector<KernelTensor *> &outputs) override {
    const auto &res_tuple = this->GetKernelTuple<N>(inputs, outputs);
    std::apply(
      [this](const auto &... args) {
        hash_id_ = transform::CalcOpApiHash(op_type_, args...);
        if (cache_hash_.count(hash_id_) == 0) {
          const bool use_huge_pages = false;
          auto return_value = GEN_EXECUTOR_CUST(op_type_, use_huge_pages, args...);
          UpdateWorkspace(return_value);
        } else {
          auto return_value = GEN_EXECUTOR_BOOST(op_type_, hash_id_, args...);
          UpdateWorkspace(return_value);
        }
      },
      res_tuple);
  }
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override {
    ParseGenExecutor(GenExecutor(inputs, outputs));
    RunOp(stream_ptr, workspace);
    return true;
  }

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()
  template <typename... Ts>
  auto GenExecutor(const std::vector<Ts> &... vecs) {
    const auto &op_type = this->op_type_;
    const auto &hash_id = this->hash_id_;
    const auto &res_tuple = this->GetKernelTuple<N>(vecs...);
    auto executor_info = std::apply(
      [&op_type, &hash_id](const auto &... args) { return GEN_EXECUTOR_BOOST(op_type, hash_id, args...); }, res_tuple);
    return executor_info;
  }
};

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_CUSTOM_ACLNN_KERNEL_MOD_H_
