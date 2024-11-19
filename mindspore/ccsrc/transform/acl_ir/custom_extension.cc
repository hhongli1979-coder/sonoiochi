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
#include "transform/acl_ir/custom_extension.h"
#include "transform/acl_ir/convert_utils.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/acl_convert.h"
#include "runtime/pynative/op_runner.h"
#include "mindspore/ops/kernel/common/pyboost/pyboost_utils.h"

namespace mindspore::transform::custom {
MemBlock::MemBlock(size_t size) {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  ptr_ = device_context->device_res_manager_->AllocateMemory(size, stream_id);
  if (ptr_ == nullptr) {
    MS_LOG(EXCEPTION) << "Alloc failed, size:" << size << ", stream_id:" << stream_id;
  }
}

MemBlock::~MemBlock() {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  device_context->device_res_manager_->FreeMemory(ptr_);
}

void *CustomUtils::GetCurrentStream() {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  return device_context->device_res_manager_->GetStream(stream_id);
}

void *CustomUtils::AllocateMemory(size_t size) {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  return device_context->device_res_manager_->AllocateMemory(size, stream_id);
}
void CustomUtils::FreeMemory(void *ptr) {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  return device_context->device_res_manager_->FreeMemory(ptr);
}

aclTensor *CustomUtils::ConvertTensorImpl(const api::TensorPtr &api_tensor) {
  MS_EXCEPTION_IF_NULL(api_tensor);
  auto tensor = std::dynamic_pointer_cast<tensor::Tensor>(api_tensor->impl());
  MS_EXCEPTION_IF_NULL(tensor);
  static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
  if (aclCreateTensor == nullptr) {
    return nullptr;
  }
  auto shape = tensor->shape();
  const auto shape_size = shape.size();
  aclFormat format = ACL_FORMAT_ND;
  switch (shape_size) {
    case kDim3:
      format = ACL_FORMAT_NCL;
      break;
    case kDim4:
      format = ACL_FORMAT_NCHW;
      break;
    case kDim5:
      format = ACL_FORMAT_NCDHW;
      break;
    default:
      format = ACL_FORMAT_ND;
  }
  auto acl_data_type = transform::AclConverter::ConvertType(tensor->data_type());
  auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());
  if (device_address->GetMutablePtr() == nullptr) {
    MS_LOG(EXCEPTION) << "The device memory is null, please allocate the device memory for tensor "
                      << tensor->ToString();
  }
  auto [view_shape, strides, offset, ori_dev_shape] =
    transform::AclHelper::GetViewShapeAndStride(tensor, device_address);
  auto acl_tensor = aclCreateTensor(view_shape.data(), view_shape.size(), acl_data_type, strides.data(), offset, format,
                                    ori_dev_shape.data(), ori_dev_shape.size(), device_address->GetMutablePtr());
  return acl_tensor;
}

// TODO(jiaorui) delete
aclTensor *CustomUtils::ConvertTensorImpl(const tensor::BaseTensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
  if (aclCreateTensor == nullptr) {
    return nullptr;
  }
  auto shape = tensor->shape();
  const auto shape_size = shape.size();
  aclFormat format = ACL_FORMAT_ND;
  switch (shape_size) {
    case kDim3:
      format = ACL_FORMAT_NCL;
      break;
    case kDim4:
      format = ACL_FORMAT_NCHW;
      break;
    case kDim5:
      format = ACL_FORMAT_NCDHW;
      break;
    default:
      format = ACL_FORMAT_ND;
  }
  auto acl_data_type = transform::AclConverter::ConvertType(tensor->data_type());
  auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());
  if (device_address->GetMutablePtr() == nullptr) {
    MS_LOG(EXCEPTION) << "The device memory is null, please allocate the device memory for tensor "
                      << tensor->ToString();
  }
  auto [view_shape, strides, offset, ori_dev_shape] =
    transform::AclHelper::GetViewShapeAndStride(tensor, device_address);
  auto acl_tensor = aclCreateTensor(view_shape.data(), view_shape.size(), acl_data_type, strides.data(), offset, format,
                                    ori_dev_shape.data(), ori_dev_shape.size(), device_address->GetMutablePtr());
  return acl_tensor;
}

}  // namespace mindspore::transform::custom
