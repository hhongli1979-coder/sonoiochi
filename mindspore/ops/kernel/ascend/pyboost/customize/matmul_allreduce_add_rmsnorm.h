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
#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_MATMUL_ALLREDUCE_ADD_RMSNORM_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_MATMUL_ALLREDUCE_ADD_RMSNORM_H_
#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/matmul_allreduce_add_rmsnorm.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class MatmulAllReduceAddRmsNormAscend : public pyboost::MatmulAllReduceAddRmsNorm {
 public:
  MatmulAllReduceAddRmsNormAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : MatmulAllReduceAddRmsNorm(std::move(primitive), device_context) {}
  ~MatmulAllReduceAddRmsNormAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &x1_tensor, const mindspore::tensor::BaseTensorPtr &x2_tensor,
    const mindspore::tensor::BaseTensorPtr &bias_tensor, const mindspore::tensor::BaseTensorPtr &residual_tensor,
    const mindspore::tensor::BaseTensorPtr &gamma_tensor, const mindspore::FP32ImmPtr &epsilon,
    const mindspore::StringImmPtr &group, const mindspore::Int64ImmPtr &reduce_op,
    const mindspore::Int64ImmPtr &comm_turn, const mindspore::Int64ImmPtr &stream_mode) override;

  void MatmulAllReduceAddRmsNormAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x1_tensor,
                                                  const BaseTensorPtr &x2_tensor, const BaseTensorPtr &bias_tensor,
                                                  const BaseTensorPtr &residual_tensor,
                                                  const BaseTensorPtr &gamma_tensor, const FP32ImmPtr &epsilon,
                                                  const StringImmPtr &group, const Int64ImmPtr &reduction,
                                                  const Int64ImmPtr &comm_turn, const Int64ImmPtr &stream_mode);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_MATMUL_ALLREDUCE_ADD_RMSNORM_H_
