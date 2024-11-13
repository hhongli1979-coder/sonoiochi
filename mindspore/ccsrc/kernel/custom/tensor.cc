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

#include "custom/tensor.h"
#include <string>
#include "ir/tensor.h"
#include "utils/ms_context.h"
#include "mindspore/ops/kernel/common/pyboost/pyboost_utils.h"
#include "runtime/pynative/op_runner.h"
#include "runtime/device/device_address_utils.h"

namespace mindspore::custom {
using TensorImpl = mindspore::tensor::Tensor;

Tensor::Tensor(const std::shared_ptr<TensorImpl> &impl) : impl_(impl) { MS_EXCEPTION_IF_NULL(impl); }

const ShapeVector &Tensor::shape() const { return impl_->shape(); }

void Tensor::set_shape(const ShapeVector &shape) { (void)impl_->set_shape(shape); }

TypeId Tensor::data_type() const { return impl_->data_type(); }

void Tensor::set_data_type(const TypeId data_type) { (void)impl_->set_data_type(data_type); }

const void *Tensor::host_data() const { return impl_->data_c(); }

void *Tensor::host_data() { return impl_->data_c(); }

const void *Tensor::device_data() const {
  const auto &addr = impl_->device_address();
  if (addr == nullptr) {
    return nullptr;
  }
  return addr->GetMutablePtr();
}

void *Tensor::device_data() {
  const auto &addr = impl_->device_address();
  if (addr == nullptr) {
    return nullptr;
  }
  return addr->GetMutablePtr();
}

size_t Tensor::DataSize() const { return impl_->DataSize(); }

size_t Tensor::Size() const { return impl_->Size(); }

Tensor Tensor::Empty(TypeId dtype, const ShapeVector &shape) {
  auto impl = std::make_shared<TensorImpl>(dtype, shape);
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_target = context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  auto device_context = runtime::OpRunner::GetDeviceContext(device_target);
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  std::vector<tensor::BaseTensorPtr> base_tensor_vec{impl->cast<tensor::BaseTensorPtr>()};
  runtime::DeviceAddressUtils::CreateOutputTensorAddress(device_context, stream_id, base_tensor_vec);
  runtime::DeviceAddressUtils::MallocForOutputs(device_context, base_tensor_vec);
  return Tensor(impl);
}
}  // namespace mindspore::custom
