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
#include "kernel/ascend/opapi/aclnn/ring_attention_update_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "plugin/res_manager/ascend/op_adapter/op_adapter_base.h"
#include "infer/ops_func_impl/ring_attention_update.h"

namespace mindspore {
namespace kernel {

std::vector<int64_t> RingAttentionUpdateAscend::TensorToVector(const std::string &tensor_name,
                                                               KernelTensor *const tensor_ptr) {
  MS_EXCEPTION_IF_NULL(tensor_ptr);
  std::vector<int64_t> res;
  if (tensor_ptr->type_id() == kMetaTypeNone) {
    return res;
  }
  // check tensor shape
  MS_EXCEPTION_IF_NULL(primitive_);
  auto shape = tensor_ptr->GetShapeVector();
  if (shape.size() != 1) {
    auto print_shape = [](const ShapeVector &shape) -> std::string {
      std::ostringstream oss;
      oss << "[";
      for (size_t i = 0; i < shape.size(); i++) {
        if (i != 0) {
          oss << ", " << shape[i];
        } else {
          oss << shape[i];
        }
      }
      oss << "]";
      return oss.str();
    };
    MS_EXCEPTION(TypeError) << "For " << primitive_->name() << ", the input " << tensor_name
                            << " for conversion to array must be 1 dimension, but got " << shape.size()
                            << " dimension with shape " << print_shape(shape);
  }
  // check tensor type
  TypeId dtype_id = tensor_ptr->dtype_id();
  if (dtype_id != TypeId::kNumberTypeInt64 && dtype_id != TypeId::kNumberTypeInt32) {
    MS_EXCEPTION(TypeError) << "For " << primitive_->name() << ", the input " << tensor_name
                            << " for conversion to array must be of type Int32 or Int64, "
                            << "but got " << TypeIdToString(dtype_id);
  }
  // collect tensor elements to vector
  if (dtype_id == kNumberTypeInt64) {
    res = tensor_ptr->GetValueWithCheck<std::vector<int64_t>>();
  } else {
    std::vector<int32_t> vector_int32 = tensor_ptr->GetValueWithCheck<std::vector<int32_t>>();
    res.assign(vector_int32.begin(), vector_int32.end());
  }
  return res;
}

void RingAttentionUpdateAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  auto layout = device::ascend::ConvertKernelTensor<int64_t>(inputs[kIndex7]);
  auto layout_str = device::ascend::FASInputLayoutMode::ConvertEnumToString(layout);
  if (layout_str != "SBH" && layout_str != "TND") {
    MS_EXCEPTION(ValueError) << "For RingAttentionUpdate, the value of 'layout' must be SBH/TND.";
  }
  if (layout_str == "TND" && inputs[kIndex6]->GetType()->type_id() == kMetaTypeNone) {
    MS_LOG(EXCEPTION) << "For 'RingAttentionUpdate', 'actual_seq_qlen' cannot be None when layout is TND.";
  }
  std::shared_ptr<KernelTensor> actual_seq_qlen_tensor;
  auto actual_seq_qlen_ptr = inputs[kIndex6];
  std::vector<int64_t> actual_seq_qlen_vector;
  actual_seq_qlen_vector = TensorToVector("actual_seq_qlen", actual_seq_qlen_ptr);
  if (layout_str == "SBH") {
    auto shape = std::make_shared<abstract::TensorShape>(ShapeVector{});
    auto type = kInt64;
    auto value = MakeValue(0);
    actual_seq_qlen_tensor = std::make_shared<KernelTensor>(shape, type, value);
    actual_seq_qlen_ptr = actual_seq_qlen_tensor.get();
  } else {
    if (!CheckSeqList(actual_seq_qlen_vector, inputs[kIndex0]->GetShapeVector())) {
      MS_LOG(EXCEPTION)
        << "For 'RingAttentionUpdate', 'actual_seq_qlen' must be non-decreasing array starts with 0 and "
           "the last number is equal to T.";
    }
  }
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputs[kIndex3], inputs[kIndex4],
                        inputs[kIndex5], actual_seq_qlen_ptr, layout_str, outputs[kIndex0], outputs[kIndex1],
                        outputs[kIndex2]);
}

bool RingAttentionUpdateAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto layout = device::ascend::ConvertKernelTensor<int64_t>(inputs[kIndex7]);
  auto layout_str = device::ascend::FASInputLayoutMode::ConvertEnumToString(layout);
  std::shared_ptr<KernelTensor> actual_seq_qlen_tensor;
  auto actual_seq_qlen_ptr = inputs[kIndex6];
  std::vector<int64_t> actual_seq_qlen_vector;
  actual_seq_qlen_vector = TensorToVector("actual_seq_qlen", actual_seq_qlen_ptr);
  if (layout_str == "SBH") {
    auto shape = std::make_shared<abstract::TensorShape>(ShapeVector{});
    auto type = kInt64;
    auto value = MakeValue(0);
    actual_seq_qlen_tensor = std::make_shared<KernelTensor>(shape, type, value);
    actual_seq_qlen_ptr = actual_seq_qlen_tensor.get();
  } else {
    if (!CheckSeqList(actual_seq_qlen_vector, inputs[kIndex0]->GetShapeVector())) {
      MS_LOG(EXCEPTION) << "For 'RingAttentionUpdate', 'actual_seq_qlen' must be non-decreasing array and the last "
                           "number is equal to T.";
    }
  }
  RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], inputs[kIndex3], inputs[kIndex4],
        inputs[kIndex5], actual_seq_qlen_ptr, layout_str, outputs[kIndex0], outputs[kIndex1], outputs[kIndex2]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(RingAttentionUpdate, RingAttentionUpdateAscend);
}  // namespace kernel
}  // namespace mindspore
