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
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "plugin/device/ascend/hal/hardware/ascend_collective_comm/ascend_collective_comm_lib.h"
#include "kernel/ascend/opapi/aclnn/matmul_allreduce_add_rmsnorm_aclnn_kernel.h"

namespace mindspore {
namespace kernel {
std::tuple<std::string, double, std::string, int64_t, int64_t>
MatmulAllReduceAddRmsNormAscend::MatmulAllReduceAddRmsNormGenerate(const std::vector<KernelTensor *> &inputs, 
                                                                   const std::vector<KernelTensor *> &outputs) {
  auto eps_dtype_id = inputs[kIndex5]->dtype_id();
  auto eps = (eps_dtype_id == kNumberTypeFloat32) ? static_cast<double>(inputs[kIndex5]->GetValueWithCheck<float>())
                                              : inputs[kIndex5]->GetValueWithCheck<double>();
  auto group = inputs[kIndex6]->GetValueWithCheck<std::string>();
  auto reduceOp = inputs[kIndex7]->GetValueWithCheck<std::string>();
  auto commTurn = inputs[kIndex8]->GetValueWithCheck<int64_t>();
  auto streamMode = inputs[kIndex9]->GetValueWithCheck<int64_t>();
  auto inner_hccl_comm_name = device::ascend::AscendCollectiveCommLib::GetInstance().HcclInnerCommName(group);
  
  auto bias_shape_vector = inputs[kIndex2]->GetShapeVector();
  bool is_bias_empty_ = std::any_of(bias_shape_vector.begin(), bias_shape_vector.end(),
                                         [](const int64_t &dim) { return dim == 0; });

  // auto bias_tensor_shape_ptr = bias_shape_ptr->cast<abstract::TensorShapePtr>();
  // is_bias_empty_ = bias_tensor_shape_ptr->IsDimZero();
  if (is_bias_empty_) {
    MS_LOG(ERROR) << "bias is empty.";
  } else {
    MS_LOG(ERROR) << "bias is not empty.";
  }

  return std::make_tuple(inner_hccl_comm_name, eps, reduceOp, commTurn, streamMode);
}

void MatmulAllReduceAddRmsNormAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  auto params = MatmulAllReduceAddRmsNormGenerate(inputs, outputs);
  const auto &group_ = std::get<0>(params);
  const auto &eps_ = std::get<1>(params);
  const auto &reduceOp_ = std::get<2>(params);
  const auto &commTurn_ = std::get<3>(params);
  const auto &streamMode_ = std::get<4>(params);

  if (is_bias_empty_) {
    GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], nullptr, inputs[kIndex3], inputs[kIndex4], eps_,
                        group_, reduceOp_, commTurn_, streamMode_, outputs[kIndex0], outputs[kIndex1]);
  } else {
    GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputs[kIndex3], inputs[kIndex4], eps_,
                        group_, reduceOp_, commTurn_, streamMode_, outputs[kIndex0], outputs[kIndex1]);
  }
}

bool MatmulAllReduceAddRmsNormAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &workspace,
                                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto params = MatmulAllReduceAddRmsNormGenerate(inputs, outputs);
  const auto &group_ = std::get<0>(params);
  const auto &eps_ = std::get<1>(params);
  const auto &reduceOp_ = std::get<2>(params);
  const auto &commTurn_ = std::get<3>(params);
  const auto &streamMode_ = std::get<4>(params);

  if (is_bias_empty_) {
    RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], nullptr, inputs[kIndex3], inputs[kIndex4],
        eps_, group_, reduceOp_, commTurn_, streamMode_, outputs[kIndex0], outputs[kIndex1]);
  } else {
    RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputs[kIndex3], inputs[kIndex4],
        eps_, group_, reduceOp_, commTurn_, streamMode_, outputs[kIndex0], outputs[kIndex1]);
  }     
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MatmulAllReduceAddRmsNorm, MatmulAllReduceAddRmsNormAscend);
}  // namespace kernel
}  // namespace mindspore