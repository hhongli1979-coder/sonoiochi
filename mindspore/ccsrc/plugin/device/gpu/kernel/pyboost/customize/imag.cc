/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/pyboost/customize/imag.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/select.h"
#include "mindspore/core/ops/framework_ops.h"
#include "plugin/factory/ms_factory.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/hal/device/gpu_device_manager.h"
#include "kernel/kernel_mod_cache.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
inline TypeId toRealValueType(TypeId t) {
  switch (t) {
    case kNumberTypeComplex64:
      return kNumberTypeFloat32;
    case kNumberTypeComplex128:
      return kNumberTypeFloat64;
    default:
      return t;
  }
}

inline std::vector<int64_t> CalcShape(const std::vector<int64_t> &old_shape) {
  std::vector<int64_t> res(old_shape.size() + 1);
  std::copy(old_shape.begin(), old_shape.end(), res.begin());
  // last dimension will always have two elements containing the real and imag vals
  res.back() = 2;
  return res;
}

inline std::vector<int64_t> CalcStrides(const std::vector<int64_t> &old_strides) {
  std::vector<int64_t> res(old_strides.size() + 1);
  for (size_t i = 0; i < old_strides.size(); i++) {
    res[i] = old_strides[i] * 2;
  }
  res.back() = 1;
  return res;
}
}  // namespace
tensor::TensorPtr ImagAGPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "Call start";
  MS_EXCEPTION_IF_NULL(input_tensor);

  const size_t num = 2;
  auto index = std::make_shared<Int64Imm>(1);
  size_t old_storage_offset = 0;
  std::vector<int64_t> old_strides;
  std::vector<int64_t> ori_shape;
  std::vector<int64_t> ori_strides;
  auto old_shape = input_tensor->shape();
  auto old_storage_info = input_tensor->storage_info();
  if (old_storage_info == nullptr) {
    old_strides = ops::GetOriStrides(old_shape);
  } else {
    old_strides = old_storage_info->strides;
    old_storage_offset = old_storage_info->storage_offset;
  }

  auto new_shape = CalcShape(old_shape);
  auto new_strides = CalcStrides(old_strides);
  auto new_storage_offset = old_storage_offset * num;
  if (old_storage_info == nullptr) {
    ori_shape = new_shape;
    ori_strides = new_strides;
  } else {
    ori_shape = CalcShape(old_storage_info->ori_shape);
    ori_strides = CalcStrides(old_storage_info->ori_strides);
  }
  auto new_storage_info = std::make_shared<TensorStorageInfo>(new_shape, new_strides, new_storage_offset, ori_shape,
                                                              ori_strides, ops::IsContiguous(new_shape, new_strides));
  TypeId data_type = toRealValueType(input_tensor->data_type());

  auto real_tensor = std::make_shared<tensor::Tensor>(data_type, new_shape, input_tensor->data_c(), data_type);
  real_tensor->set_storage_info(new_storage_info);
  auto device_context = op->device_context();
  PyBoostUtils::PrepareOpInputs(device_context, real_tensor);

  auto select_op = CREATE_PYBOOST_OP(Select, kGPUDevice);
  auto output_tensor = select_op->Call(real_tensor, std::make_shared<Int64Imm>(real_tensor->DataDim() - 1), index);
  op->set_input_abs({real_tensor->ToAbstract()});
  op->set_output_abs(output_tensor->ToAbstract());
  op->set_outputs({output_tensor});
  return output_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
