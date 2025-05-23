/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "kernel/ascend/opapi/aclnn/grouped_matmul_swiglu_quant_aclnn_kernel.h"
#include <algorithm>
#include <iterator>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "common/kernel.h"
#include "runtime/device/kernel_runtime.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
namespace grouped_matmul_swiglu_quant {
namespace {
// input index
constexpr size_t kXIndex = 0;
constexpr size_t kWeightIndex = 1;
constexpr size_t kWeightScaleIndex = 2;
constexpr size_t kXScaleIndex = 3;
constexpr size_t kGroupListIndex = 4;
constexpr size_t kBiasIndex = 5;
constexpr size_t kOffsetIndex = 6;
// output index
constexpr size_t kOuputIndex = 0;
constexpr size_t kOuputScaleIndex = 1;
constexpr size_t kOuputOffsetIndex = 2;
}  // namespace

TensorStorageInfoPtr CreateTensorStorageInfoPtr(const ShapeVector &nz_shape, TensorStorageInfoPtr storage_info) {
  auto strides = nz_shape;
  if (!strides.empty()) {
    strides.erase(strides.begin());
  }
  strides.push_back(1);
  for (int64_t i = static_cast<int64_t>(nz_shape.size()) - kIndex2; i >= 0; i--) {
    strides[i] *= strides[i + 1];
  }
  TensorStorageInfoPtr new_storage_info =
    std::make_shared<TensorStorageInfo>(nz_shape, strides, storage_info->storage_offset, storage_info->ori_shape,
                                        storage_info->ori_strides, storage_info->is_contiguous, storage_info->ori_size);
  return new_storage_info;
}

void GroupedMatmulSwigluQuantAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                      const std::vector<KernelTensor *> &outputs) {
  weight_ = inputs[kWeightIndex]->CloneKernelTensor();
  const auto &storage_info = weight_->tensor_storage_info();
  if (storage_info != nullptr && !storage_info->is_contiguous) {
    MS_LOG(EXCEPTION) << "Currently, GroupedMatmulSwigluQuant does not support noncontiguous input tensor, "
                      << "but got noncontiguous input tensor: " << weight_->ToString()
                      << ", storage info: " << storage_info->ToString();
  }
  auto w_shape = weight_->GetShapeVector();
  w_shape =
    trans::DeviceShapeTransfer().GetDeviceShapeByFormat(w_shape, weight_->GetStringFormat(), weight_->dtype_id());
  weight_->SetShapeVector(w_shape);
  if (storage_info != nullptr) {
    weight_->set_tensor_storage_info(CreateTensorStorageInfoPtr(w_shape, storage_info));
  }
  GetWorkspaceForResize(inputs[kXIndex], weight_.get(), inputs[kBiasIndex], inputs[kOffsetIndex],
                        inputs[kWeightScaleIndex], inputs[kXScaleIndex], inputs[kGroupListIndex], outputs[kOuputIndex],
                        outputs[kOuputScaleIndex], outputs[kOuputOffsetIndex]);
}

bool GroupedMatmulSwigluQuantAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &workspace,
                                            const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  MS_EXCEPTION_IF_NULL(weight_);
  weight_->set_device_ptr(inputs[kWeightIndex]->device_ptr());
  RunOp(stream_ptr, workspace, inputs[kXIndex], weight_.get(), inputs[kBiasIndex], inputs[kOffsetIndex],
        inputs[kWeightScaleIndex], inputs[kXScaleIndex], inputs[kGroupListIndex], outputs[kIndex0],
        outputs[kOuputScaleIndex], outputs[kOuputOffsetIndex]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(GroupedMatmulSwigluQuant, GroupedMatmulSwigluQuantAscend);
}  // namespace grouped_matmul_swiglu_quant
}  // namespace kernel
}  // namespace mindspore
