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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_PYBOOST_CUSTOM_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_PYBOOST_CUSTOM_ACLNN_KERNEL_MOD_H_
#include <vector>
#include <string>
#include <utility>
#include <memory>
#include "ops/base_operator.h"
#include "utils/ms_context.h"
#include "transform/acl_ir/acl_convert.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/kernel/opapi/aclnn/custom_aclnn_kernel.h"
#include "kernel/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {

template <size_t N>
class PyboostCustomAclnnKernelMod : public AclnnKernelMod {
 public:
  explicit PyboostCustomAclnnKernelMod(std::string op_type) : AclnnKernelMod(std::move(op_type)) {}
  ~PyboostCustomAclnnKernelMod() = default;

  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
    auto [ws_size, executor_handle, release_function] = GenExecutor(inputs, outputs);

    if (ws_size == 0) {
      RUN_OP_API_ASYNC(aclnn_name, ws_ptr, ws_size, executor, stream, release_func);
    } else {
      auto workspace_device_address =
        runtime::DeviceAddressUtils::CreateWorkspaceAddressWithoutKernelTensor(device_context, stream_id, ws_size);
      RUN_OP_API_ASYNC(aclnn_name, ws_ptr, ws_size, executor, stream, release_func);
    }
  }

 private:
  template <typename... Ts>
  auto GenExecutor(const std::vector<Ts> &... vecs) {
    const auto &op_type = this->op_type_;
    const auto &res_tuple = this->GetKernelTuple<N>(vecs...);
    auto executor_info =
      std::apply([&op_type](const auto &... args) { return GEN_EXECUTOR(op_type, args...); }, res_tuple);
    return executor_info;
  }

  std::shared_ptr<pyboost::OpRunner> &op;
};

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_PYBOOST_CUSTOM_ACLNN_KERNEL_MOD_H_
