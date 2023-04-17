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
#include "plugin/device/ascend/kernel/acl/acl_kernel_mod.h"

#include <vector>
#include <map>
#include <set>
#include <algorithm>
#include "ir/tensor.h"
#include "include/backend/anf_runtime_algorithm.h"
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

void AclKernelMod::GetInputInfo(const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<std::string> &input_formats, const std::vector<TypeId> &input_types) {
  if (input_formats.size() != input_types.size() || input_formats.size() != inputs.size()) {
    MS_LOG(EXCEPTION) << "Acl kernel's input size is not equal with" << input_formats.size() << " - "
                      << input_types.size() << " - " << inputs.size();
  }

  size_t idx = 0;
  for (auto &input : inputs) {
    MS_EXCEPTION_IF_NULL(input);
    TensorParams params;
    params.data_type = input->GetDtype();

    auto shape = input->GetShapeVector();
    auto device_shape = shape;
    if (!IsValidShape(shape)) {
      // early stop if any input shape contains -1/-2, which means input shape is dynamic
      MS_LOG(EXCEPTION) << "In Resize function, input shape must be valid!";
    }
    // TODO(XXX): Special trans(reshape type, nd->nchw/nhwc)
    MS_LOG(INFO) << "wyc debug, GetInputInfo, idx: " << idx << ", device_shape: " << device_shape;
    params.ori_format = transform::AclHelper::ConvertOriginShapeAndFormat(anf_node_.lock(), idx, true, &shape);
    params.ori_shape = shape;
    params.dev_format = input_formats[idx];
    device_shape = trans::TransShapeToDevice(shape, input_formats[idx], input_types[idx]);
    params.dev_shape = device_shape;
    (void)input_params_.emplace_back(params);
    ++idx;
  }
}

int AclKernelMod::GetOutputInfo(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &outputs,
                                const std::vector<std::string> &output_formats,
                                const std::vector<TypeId> &output_types) {
  int ret = KRET_OK;
  if (output_formats.size() != output_types.size() || output_formats.size() != outputs.size()) {
    MS_LOG(EXCEPTION) << "Acl kernel's input size is not equal with" << output_formats.size() << " - "
                      << output_types.size() << " - " << outputs.size();
  }

  size_t idx = 0;
  for (auto &output : outputs) {
    MS_EXCEPTION_IF_NULL(output);
    TensorParams params;
    params.data_type = output->GetDtype();
    size_t type_size = GetTypeByte(TypeIdToType(params.data_type));
    size_t tensor_size = 0;

    auto shape = output->GetShapeVector();
    params.ori_format = transform::AclHelper::ConvertOriginShapeAndFormat(anf_node_.lock(), idx, false, &shape);
    auto device_shape = shape;
    if (!IsValidShape(shape)) {
      auto max_shape = output->GetMaxShape();
      if (max_shape.empty()) {
        auto primitive = base_operator->GetPrim();
        MS_ERROR_IF_NULL(primitive);
        MS_LOG(EXCEPTION) << "For " << primitive->name()
                          << ", the max_shape should not be empty when input shape is known.";
      } else {
        tensor_size = SizeOf(max_shape) * type_size;
        ret = KRET_UNKNOWN_OUT_SHAPE;
      }
    } else {
      // TODO(XXX): Special trans(reshape type, nd->nchw/nhwc)
      device_shape = trans::TransShapeToDevice(shape, output_formats[idx], output_types[idx]);
      tensor_size = device_shape.empty()
                      ? type_size
                      : std::accumulate(device_shape.begin(), device_shape.end(), type_size, std::multiplies<size_t>());
      tensor_size = std::max(tensor_size, type_size);
    }
    params.dev_shape = device_shape;
    params.dev_format = output_formats[idx];
    params.ori_shape = shape;
    (void)output_params_.emplace_back(params);
    (void)output_size_list_.emplace_back(tensor_size);
    ++idx;
  }
  return ret;
}

int AclKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                         const std::vector<KernelTensorPtr> &outputs,
                         const std::map<uint32_t, tensor::TensorPtr> &inputs_on_host) {
  int ret = KRET_OK;
  this->inputs_ = inputs;
  this->outputs_ = outputs;
  workspace_size_list_.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  input_shapes_.clear();
  input_params_.clear();
  output_params_.clear();

  // TODO(XXX): Remove node operate.
  auto node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node);
  MS_EXCEPTION_IF_NULL(build_info);
  auto input_formats = build_info->GetAllInputFormats();
  auto input_types = build_info->GetAllInputDeviceTypes();
  GetInputInfo(inputs, input_formats, input_types);

  auto output_formats = build_info->GetAllOutputFormats();
  auto output_types = build_info->GetAllOutputDeviceTypes();
  ret = GetOutputInfo(base_operator, outputs, output_formats, output_types);

  primitive_ptr_ = base_operator->GetPrim();
  MS_ERROR_IF_NULL(primitive_ptr_);
  kernel_name_ = primitive_ptr_->name();

  // save `inputs_on_host` for using when launching kernel later
  inputs_on_host_ = inputs_on_host;

  return ret;
}

std::string AclKernelMod::DebugString() const {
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

bool AclKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  if (stream_ptr == nullptr) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr.";
    return false;
  }

  for (const auto &in_addr : inputs) {
    MS_LOG(INFO) << "wyc debug, inputs: " << in_addr->addr << ", " << in_addr->size;
  }
  for (const auto &out_addr : outputs) {
    MS_LOG(INFO) << "wyc debug, outputs: " << out_addr->addr << ", " << out_addr->size;
  }

  auto node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  transform::AclConverter converter;
  converter.ConvertToAclOpType(kernel_name_);
  converter.ConvertToAclInput(kernel_name_, inputs_on_host_, inputs, input_params_);
  converter.ConvertToAclOutput(kernel_name_, outputs, output_params_);
  converter.ConvertToAclAttr(primitive_ptr_->attrs(), kernel_name_, ms_attr_str_);
  if (!inputs_on_host_.empty()) {
    converter.ConvertInputToAclAttr(inputs_on_host_, kernel_name_);
  }
  auto lock = device::KernelRuntime::LockRuntime(stream_ptr);
  MS_LOG(WARNING) << "New acl launch:" << node->DebugString();
  MS_LOG(WARNING) << this->DebugString();
  MS_LOG(WARNING) << converter.DebugString();
  converter.Run(stream_ptr);
  return true;
}

std::vector<TaskInfoPtr> AclKernelMod::GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                               const std::vector<AddressPtr> &, uint32_t) {
  return {};
}

void AclKernelMod::SyncData() {
  auto node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  // update runtime cache
  auto op_runtime_info = node->user_data<runtime::OpRuntimeInfo>();
  if (op_runtime_info != nullptr) {
    op_runtime_info->Resize(node);
  }
}
}  // namespace kernel
}  // namespace mindspore
