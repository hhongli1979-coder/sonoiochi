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
#include "kernel/ascend/opapi/aclnn/matmul_allreduce_addrmsnorm_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "plugin/device/ascend/hal/hardware/ascend_collective_comm_lib.h"

namespace mindspore {
namespace kernel {
namespace {
std::string GetCommName(const std::string &group) {
    return device::ascend::AscendCollectiveCommLib::GetInstance().HcclInnerCommName(group);
}

std::tuple<std::string, double, std::string, int64_t, int64_t>
MatmulAllReduceAddRmsNormGenerate(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto eps_dtype_id = inputs[kIndex5]->dtype_id();
  auto eps = (eps_dtype_id == kNumberTypeFloat32) ? static_cast<double>(inputs[kIndex5]->GetValueWithCheck<float>())
                                              : inputs[kIndex5]->GetValueWithCheck<double>();
  auto group = inputs[kIndex6]->GetValueWithCheck<std::string>();
  auto reduceOp = inputs[kIndex7]->GetValueWithCheck<std::string>();
  auto commTurn = inputs[kIndex8]->GetValueWithCheck<int64_t>();
  auto streamMode = inputs[kIndex9]->GetValueWithCheck<int64_t>();
  auto inner_hccl_comm_name = GetCommName(group);
  
  return std::make_tuple(inner_hccl_comm_name, eps, reduceOp, commTurn, streamMode);
}
}  // namespace

void MatmulAllReduceAddRmsNormAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  auto params = MatmulAllReduceAddRmsNormGenerate(inputs, outputs);
  const auto &group_ = std::get<0>(params);
  const auto &eps_ = std::get<1>(params);
  const auto &reduceOp_ = std::get<2>(params);
  const auto &commTurn_ = std::get<3>(params);
  const auto &streamMode_ = std::get<4>(params);

  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputs[kIndex3], inputs[kIndex4], eps_,
                        group_, reduceOp_, commTurn_, streamMode_, outputs[kIndex0], outputs[kIndex1]);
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

  auto x1_shape_vec = inputs[0]->GetShapeVector();
  auto x2_shape_vec = inputs[1]->GetShapeVector();
  auto bias_shape_vec = inputs[2]->GetShapeVector();
  auto residual_shape_vec = inputs[3]->GetShapeVector();
  auto gamma_shape_vec = inputs[4]->GetShapeVector();

  MS_EXCEPTION_IF_NULL(inputs[0]->device_ptr());
  MS_EXCEPTION_IF_NULL(inputs[1]->device_ptr());
  MS_EXCEPTION_IF_NULL(inputs[2]->device_ptr());
  MS_EXCEPTION_IF_NULL(inputs[3]->device_ptr());
  MS_EXCEPTION_IF_NULL(inputs[4]->device_ptr());
  MS_EXCEPTION_IF_NULL(outputs[0]->device_ptr());
  MS_LOG(ERROR) << "output[0] device_ptr: " << outputs[0]->device_ptr();
  MS_EXCEPTION_IF_NULL(outputs[1]->device_ptr());
  MS_LOG(ERROR) << "output[1] device_ptr: " << outputs[1]->device_ptr();

  if (CHECK_NULL_INPUT(x1_shape_vec)) {
    MS_LOG(ERROR) << "null input tensor x1";
  }
  if (CHECK_NULL_INPUT(x2_shape_vec)) {
    MS_LOG(ERROR) << "null input tensor x2";
  }
  if (CHECK_NULL_INPUT(bias_shape_vec)) {
    MS_LOG(ERROR) << "null input tensor bias";
  }  
  if (CHECK_NULL_INPUT(residual_shape_vec)) {
    MS_LOG(ERROR) << "null input tensor residual";
  }
  if (CHECK_NULL_INPUT(gamma_shape_vec)) {
    MS_LOG(ERROR) << "null input tensor gamma";
  }

  MS_LOG(ERROR) << "group_: " << group_;
  MS_LOG(ERROR) << "eps: " << eps_;
  MS_LOG(ERROR) << "reduceOp_: " << reduceOp_;
  MS_LOG(ERROR) << "commTurn_: " << commTurn_;
  MS_LOG(ERROR) << "streamMode_: " << streamMode_;

  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputs[kIndex3], inputs[kIndex4],
        eps_, group_, reduceOp_, commTurn_, streamMode_, outputs[kIndex0], outputs[kIndex1]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MatmulAllReduceAddRmsNorm, MatmulAllReduceAddRmsNormAscend);
}  // namespace kernel
}  // namespace mindspore
