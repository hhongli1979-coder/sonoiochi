/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/acl/acl_function_executor.h"
#include <functional>
#include <algorithm>
#include <vector>
#include <map>
#include <set>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "transform/acl_ir/acl_helper.h"

namespace mindspore {
namespace kernel {
namespace {
std::string MsTensorDescString(const TensorParams &param) {
  std::stringstream ss;
  ss << "[TensorDesc] ";
  ss << "DataType = " << TypeIdToString(param.data_type);
  ss << ", Origin Format = " << param.ori_format;
  ss << ", Origin Shape = " << VectorToString(param.ori_shape);
  ss << ", Device Format = " << param.dev_format;
  ss << ", Device Shape = " << VectorToString(param.dev_shape);
  return ss.str();
}
}  // namespace

void AclFunctionExecutor::PackageInput(const size_t idx, const TypeId device_type, const std::string &format,
                                ShapeVector *shape) {
  MS_EXCEPTION_IF_NULL(shape);
  TensorParams params;
  params.data_type = device_type;
  params.ori_format = transform::AclHelper::ConvertOriginShapeAndFormat(kernel_name_, idx, format, shape);

  params.ori_shape = *shape;
  params.dev_format = format;
  params.dev_shape = trans::TransShapeToDevice(params.ori_shape, params.dev_format, device_type);
  (void)input_params_.emplace_back(params);
}

void AclFunctionExecutor::PackageOutput(const size_t idx, const TypeId device_type, const std::string &format, const ShapeVector &shape) {
  TensorParams params;
  params.data_type = device_type;
  size_t type_size = GetTypeByte(TypeIdToType(params.data_type));
  size_t tensor_size = 0;
  params.ori_format = shape.size() == kDim4 ? kOpFormat_NCHW : kOpFormat_DEFAULT;
  params.dev_format = format;
  const auto &dev_shape = trans::TransShapeToDevice(shape, params.dev_format, device_type);
  tensor_size = dev_shape.empty()
                  ? type_size
                  : std::accumulate(dev_shape.begin(), dev_shape.end(), type_size, std::multiplies<size_t>());
  tensor_size = std::max(tensor_size, type_size);
  params.ori_shape = shape;
  params.dev_shape = dev_shape;
  (void)output_params_.emplace_back(params);
}

std::string AclFunctionExecutor::DebugString() const {
  std::stringstream ss;
  ss << "[MsLaunchInfo]OpType:" << kernel_name_ << std::endl;
  for (size_t i = 0; i < input_params_.size(); ++i) {
    auto param = input_params_[i];
    ss << "InputDesc[" << i << "]:";
    ss << MsTensorDescString(param) << std::endl;
  }
  for (size_t i = 0; i < ms_attr_str_.size(); ++i) {
    ss << "Attr[" << i << "] " << ms_attr_str_[i] << std::endl;
  }
  for (size_t i = 0; i < output_params_.size(); ++i) {
    auto param = output_params_[i];
    ss << "OutputDesc[" << i << "]:";
    ss << MsTensorDescString(param) << std::endl;
  }
  return ss.str();
}

bool AclFunctionExecutor::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  if (stream_ptr == nullptr) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr.";
    return false;
  }

  MS_EXCEPTION_IF_NULL(converter_);
  converter_->Reset();
  converter_->ConvertToAclOpType(kernel_name_);
  converter_->ConvertToAclInput(kernel_name_, nullptr, inputs_on_host_, inputs, input_params_);
  converter_->ConvertToAclOutput(kernel_name_, outputs, output_params_);
  // cppcheck-suppress unreadVariable
  auto lock = device::KernelRuntime::LockRuntime(stream_ptr);
  MS_LOG(DEBUG) << this->DebugString();
  MS_LOG(DEBUG) << converter_->DebugString();
  converter_->Run(stream_ptr);
  return true;
}

}  // namespace kernel
}  // namespace mindspore
