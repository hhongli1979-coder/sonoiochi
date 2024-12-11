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

namespace ms {
using TensorImpl = mindspore::tensor::Tensor;

Tensor::Tensor(const std::shared_ptr<TensorImpl> &impl) : impl_(impl) { MS_EXCEPTION_IF_NULL(impl); }

const ShapeVector &Tensor::shape() const { return impl_->shape(); }

TypeId Tensor::dtype() const { return impl_->data_type(); }

void *Tensor::device_data() const {
  auto addr = impl_->device_address();
  if (addr == nullptr) {
    auto context = mindspore::MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context);
    auto device_target = context->get_param<std::string>(mindspore::MS_CTX_DEVICE_TARGET);
    auto device_context = mindspore::runtime::OpRunner::GetDeviceContext(device_target);
    auto stream_id = mindspore::kernel::pyboost::PyBoostUtils::cur_stream_id();
    auto impl = impl_->cast<mindspore::tensor::BaseTensorPtr>();
    mindspore::runtime::DeviceAddressUtils::CreateInputTensorAddress(device_context, stream_id, 0, impl);
    mindspore::runtime::DeviceAddressUtils::MallocForInput(device_context, {impl}, false);
    addr = impl_->device_address();
    if (addr == nullptr) {
      MS_LOG(EXCEPTION) << "Failed to create device address for input tensor " << impl_->ToString();
    }
  }
  return addr->GetMutablePtr();
}

size_t Tensor::numel() const { return impl_->DataSize(); }

size_t Tensor::bytes() const { return impl_->Size(); }

Tensor Tensor::Empty(TypeId dtype, const ShapeVector &shape) {
  auto impl = std::make_shared<TensorImpl>(dtype, shape);
  auto context = mindspore::MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_target = context->get_param<std::string>(mindspore::MS_CTX_DEVICE_TARGET);
  auto device_context = mindspore::runtime::OpRunner::GetDeviceContext(device_target);
  auto stream_id = mindspore::kernel::pyboost::PyBoostUtils::cur_stream_id();
  std::vector<mindspore::tensor::BaseTensorPtr> base_tensor_vec{impl->cast<mindspore::tensor::BaseTensorPtr>()};
  mindspore::runtime::DeviceAddressUtils::CreateOutputTensorAddress(device_context, stream_id, base_tensor_vec);
  mindspore::runtime::DeviceAddressUtils::MallocForOutputs(device_context, base_tensor_vec);
  return Tensor(impl);
}
}  // namespace ms
