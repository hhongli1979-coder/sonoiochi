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

#include "backend/common/graph_kernel/symbol_engine/integrated_kernel_mod.h"

#include <algorithm>
#include <map>
#include <functional>
#include <utility>
#include <sstream>

#include "utils/ms_utils.h"
#include "include/common/utils/utils.h"
#include "runtime/device/ms_device_shape_transfer.h"

namespace mindspore {
namespace kernel {
namespace {
template <typename T>
std::string PrintVector(const std::vector<T> &vs, const std::function<std::string(const T &)> &print_func = nullptr,
                        char separator = ',') {
  std::stringstream ss;
  ss << "[vector " << vs.size() << "][";
  for (size_t i = 0; i < vs.size(); ++i) {
    if (print_func) {
      ss << print_func(vs[i]);
    } else {
      ss << vs[i];
    }

    if (i + 1 < vs.size()) {
      ss << separator;
    }
  }
  ss << "]";
  return ss.str();
}
}  // namespace

std::ostream &operator<<(std::ostream &os, MemType t) {
  std::string str;
  switch (t) {
    case MemType::kInnerWorkspace:
      str = "InnerWorkspace";
      break;
    case MemType::kInput:
      str = "Input";
      break;
    case MemType::kOutput:
      str = "Output";
      break;
    default:
      MS_LOG(EXCEPTION) << "MemType error";
  }
  return os << str;
}

std::ostream &operator<<(std::ostream &os, const MemTensorPtr &st) {
  MS_EXCEPTION_IF_NULL(st);
  os << st->ToString();
  return os;
}

void MemTensor::IncRefCnt(size_t cnt) { cur_ref_ += cnt; }

void MemTensor::DecRefCnt(size_t cnt) {
  if (cur_ref_ <= 0) {
    ResetRefCnt();
  }

  cur_ref_ -= cnt;

  if (cur_ref_ > 0) {
    return;
  }

  if (type_ == MemType::kInnerWorkspace) {
    MS_EXCEPTION_IF_NULL(mem_mng_);
    mem_mng_->ReleaseMem(offset_, size_);
  }
}

void MemTensor::set_index(size_t idx) {
  if (type_ == MemType::kInnerWorkspace) {
    MS_LOG(EXCEPTION) << "This MemTensor is a inner workspace type!";
  }
  index_ = idx;
}

size_t MemTensor::index() const {
  if (type_ == MemType::kInnerWorkspace) {
    MS_LOG(EXCEPTION) << "This MemTensor is a inner workspace type!";
  }
  return index_;
}

void MemTensor::set_offset(size_t offset) {
  if (type_ != MemType::kInnerWorkspace) {
    MS_LOG(EXCEPTION) << "This MemTensor is not a inner workspace type, but " << type_ << "!";
  }
  offset_ = offset;
}

size_t MemTensor::offset() const {
  if (type_ != MemType::kInnerWorkspace) {
    MS_LOG(EXCEPTION) << "This MemTensor is not a inner workspace type, but " << type_ << "!";
  }
  return offset_;
}

std::string MemTensor::ToString() const {
  std::stringstream ss;
  ss << "MemTensor{MemType:" << type() << ",";
  if (type() == MemType::kInnerWorkspace) {
    ss << "Offset:" << offset();
  } else {
    ss << "Index:" << index();
  }
  ss << ",Size:" << size() << "}";
  return ss.str();
}

IntegratedKernelMod::IntegratedKernelMod(const OrderedMap<AnfNodePtr, KernelArgs> &kernel_args_map) {
  kernel_args_map_ = kernel_args_map;
  mem_mng_ = std::make_shared<BaseMemManager>();
}

void IntegratedKernelMod::DumpArgs() const {
  if (!IS_OUTPUT_ON(mindspore::kDebug)) {
    return;
  }

  std::stringstream ss;
  ss << "==========================================================================================================";
  ss << "Tensor arguments: " << std::endl;
  size_t i = 0;
  auto tensor_args_size = tensor_args_map_.size();
  for (const auto &[node, tensor_args] : tensor_args_map_) {
    ss << "  -[" << ++i << "/" << tensor_args_size << "] " << node << "(" << node->fullname_with_scope() << "), "
       << PrintMemTensorArgs(tensor_args) << std::endl;
  }

  ss << "Kernel arguments: " << std::endl;
  i = 0;
  auto kernel_args_size = kernel_args_map_.size();
  for (const auto &iter : kernel_args_map_) {
    const auto &cnode = iter.first;
    ss << "  -[" << ++i << "/" << kernel_args_size << "] " << cnode << "(" << cnode->fullname_with_scope() << ")"
       << std::endl;
  }
  ss << "==========================================================================================================";

  MS_LOG(DEBUG) << ss.str();
}

std::string IntegratedKernelMod::PrintLaunchArgs(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<kernel::AddressPtr> &workspaces,
                                                 const std::vector<kernel::AddressPtr> &outputs) const {
  auto addr_print = [](const kernel::AddressPtr &addr_ptr) -> std::string {
    MS_EXCEPTION_IF_NULL(addr_ptr);
    std::stringstream ss;
    ss << "<" << addr_ptr->addr << "|" << addr_ptr->size << ">";
    return ss.str();
  };
  std::stringstream args_str;
  args_str << "Inputs address: " << PrintVector<kernel::AddressPtr>(inputs, addr_print)
           << "; workspaces address: " << PrintVector<kernel::AddressPtr>(workspaces, addr_print)
           << "; outputs address: " << PrintVector<kernel::AddressPtr>(outputs, addr_print);
  return args_str.str();
}

std::string IntegratedKernelMod::PrintMemTensorArgs(const MemTensorArgs &args) const {
  auto tensor_print = [this](const size_t &tensor_id) -> std::string {
    auto tensor = mem_tensors_.at(tensor_id);
    MS_EXCEPTION_IF_NULL(tensor);
    return tensor->ToString();
  };
  std::stringstream tensors_str;
  tensors_str << "MemTensors:{Inputs:" << PrintVector<size_t>(args.input_ids, tensor_print)
              << "; Workspaces:" << PrintVector<size_t>(args.workspace_ids, tensor_print)
              << "; Outputs:" << PrintVector<size_t>(args.output_ids, tensor_print) << "}.";
  return tensors_str.str();
}

void IntegratedKernelMod::CheckArgsValid() const {
  if (tensor_args_map_.size() != (kernel_args_map_.size() + outer_inputs_.size())) {
    MS_LOG(EXCEPTION) << "Kernel Tensor map size(" << (tensor_args_map_.size() - outer_inputs_.size())
                      << ") differ from KernelArgs map size(" << kernel_args_map_.size() << ")!";
  }
}

ShapeArray IntegratedKernelMod::QueryOutputShapes(const AnfNodePtr &kernel) const {
  ShapeArray output_shapes;
  auto output_num = AnfAlgo::GetOutputTensorNum(kernel);
  output_shapes.reserve(output_num);
  for (size_t output_index = 0; output_index < output_num; ++output_index) {
    (void)output_shapes.emplace_back(common::AnfAlgo::GetOutputInferShape(kernel, output_index));
  }
  return output_shapes;
}

bool IntegratedKernelMod::Init(const BaseOperatorPtr &, const std::vector<KernelTensorPtr> &,
                               const std::vector<KernelTensorPtr> &) {
  if (mem_mng_ == nullptr) {
    return false;
  }

  outer_input_tensor_args_.clear();
  outer_input_tensor_args_.reserve(outer_inputs_.size());
  for (size_t i = 0; i < outer_inputs_.size(); ++i) {
    auto outer_input_tensor = std::make_shared<MemTensor>();
    outer_input_tensor->set_type(MemType::kInput);
    outer_input_tensor->set_index(i);
    MemTensorArgs tensor_arg{{}, {}, {mem_tensors_.size()}};
    mem_tensors_.push_back(outer_input_tensor);
    outer_input_tensor_args_.push_back(tensor_arg);
    tensor_args_map_.emplace(outer_inputs_[i], tensor_arg);
  }

  for (const auto &kernel : inner_kernels_) {
    std::vector<size_t> in_tensor_ids;
    auto input_num = common::AnfAlgo::GetInputTensorNum(kernel);
    for (size_t i = 0; i < input_num; ++i) {
      auto [prev_node, prev_out_idx] = common::AnfAlgo::GetPrevNodeOutput(kernel, i);
      auto args_iter = tensor_args_map_.find(prev_node);
      if (args_iter == tensor_args_map_.end()) {
        MS_LOG(EXCEPTION) << "Cannot find inputs MemTensor for " << kernel->fullname_with_scope() << "!";
      }
      auto &args = args_iter->second;
      auto in_tensor_id = args.output_ids.at(prev_out_idx);
      auto in_tensor = mem_tensors_[in_tensor_id];
      in_tensor->IncTotalRefCnt();
      in_tensor_ids.push_back(in_tensor_id);
    }

    // Later will change the global outputs' type.
    std::vector<size_t> out_tensor_ids;
    auto output_num = AnfAlgo::GetOutputTensorNum(kernel);
    for (size_t i = 0; i < output_num; ++i) {
      auto out_tensor = std::make_shared<MemTensor>(mem_mng_);
      out_tensor->set_type(MemType::kInnerWorkspace);
      out_tensor_ids.push_back(mem_tensors_.size());
      mem_tensors_.push_back(out_tensor);
    }

    // Workspaces will change dynamically, so do it in Resize.
    tensor_args_map_.emplace(kernel, MemTensorArgs{in_tensor_ids, {}, out_tensor_ids});
  }

  // Update the global output tensors.
  for (size_t i = 0; i < inner_output_anchors_.size(); ++i) {
    auto &[real_out_node, out_idx] = inner_output_anchors_[i];
    if (auto args_iter = tensor_args_map_.find(real_out_node); args_iter != tensor_args_map_.end()) {
      auto tensor = mem_tensors_[args_iter->second.output_ids[out_idx]];
      tensor->set_type(MemType::kOutput);
      tensor->set_index(i);
      continue;
    }
    MS_LOG(ERROR) << "The " << i << "th output tensor is not exist in func graph!!!";
    return false;
  }

  CheckArgsValid();
  DumpArgs();

  return true;
}

bool IntegratedKernelMod::UpdateMem(const CNodePtr &kernel, KernelArgs *args) {
  auto tensor_args_iter = tensor_args_map_.find(kernel);
  if (tensor_args_iter == tensor_args_map_.end()) {
    MS_LOG(ERROR) << "Cannot find element for " << kernel->fullname_with_scope() << "(" << kernel
                  << ") in ShapePacketKernel!";
    return false;
  }
  auto &tensor_args = tensor_args_iter->second;
  auto input_num = common::AnfAlgo::GetInputTensorNum(kernel);
  std::vector<MemTensorPtr> latter_to_process;
  for (size_t i = 0; i < input_num; ++i) {
    auto input_with_index = common::AnfAlgo::GetPrevNodeOutput(kernel, i);
    const auto &input_shapes = node_shape_cache_[input_with_index.first];
    if (input_shapes.first.size() <= input_with_index.second) {
      MS_LOG(ERROR) << "The node_shape_cache for " << kernel->fullname_with_scope()
                    << " is invalid: " << input_shapes.first.size() << " vs " << input_with_index.second;
      return false;
    }
    args->inputs[i]->SetShapeVector(input_shapes.first[input_with_index.second]);
    args->inputs[i]->SetDeviceShapeAdaptively(input_shapes.second[input_with_index.second]);

    // Update the depend data.
    auto tensor = mem_tensors_[tensor_args.input_ids[i]];
    if (tensor->type() == MemType::kInput) {
      const auto &input = inputs_[tensor->index()];
      args->inputs[i]->SetHostData(input->GetHostData());
      args->inputs[i]->SetData(input->GetData());
    }
    latter_to_process.push_back(tensor);
  }

  auto &output_shapes = node_shape_cache_[kernel];
  auto &cur_outputs = output_shapes.first = QueryOutputShapes(kernel);
  output_shapes.second.resize(cur_outputs.size());
  for (size_t i = 0; i < cur_outputs.size(); ++i) {
    args->outputs[i]->SetShapeVector(cur_outputs[i]);
    auto format = GetFormatFromEnumToStr(args->outputs[i]->GetFormat());
    auto dev_shape = trans::TransShapeToDevice(cur_outputs[i], format, kernel, i, args->outputs[i]->GetDtype(), true);
    args->outputs[i]->SetDeviceShapeAdaptively(dev_shape);
    output_shapes.second[i] = std::move(dev_shape);
  }

  auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
  if (kernel_mod == nullptr) {
    return false;
  }

  kernel_mod->Resize(args->inputs, args->outputs);

  std::vector<size_t> workspace_tensor_ids;
  const auto &workspaces = kernel_mod->GetWorkspaceSizeList();
  for (auto ws : workspaces) {
    auto ws_tensor = std::make_shared<MemTensor>(mem_mng_);
    ws_tensor->set_type(MemType::kInnerWorkspace);
    ws_tensor->set_size(ws);
    ws_tensor->set_offset(mem_mng_->AllocMem(ws));
    workspace_tensor_ids.push_back(mem_tensors_.size());
    mem_tensors_.push_back(ws_tensor);
    latter_to_process.push_back(ws_tensor);
  }
  tensor_args.workspace_ids = workspace_tensor_ids;

  const auto &outputs = kernel_mod->GetOutputSizeList();
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto &output_tensor = mem_tensors_[tensor_args.output_ids[i]];
    output_tensor->set_size(outputs[i]);
    if (output_tensor->type() == MemType::kInnerWorkspace) {
      output_tensor->set_offset(mem_mng_->AllocMem(outputs[i]));
    }
  }

  for (auto &tensor : latter_to_process) {
    tensor->DecRefCnt();
  }
  return true;
}

int IntegratedKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs,
                                const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }

  address_map_.clear();
  mem_mng_->ReInit();

  const auto &input_size_list = GetInputSizeList();

  for (size_t i = 0; i < outer_input_tensor_args_.size(); ++i) {
    auto &output_tensor = mem_tensors_[outer_input_tensor_args_[i].output_ids[0]];
    output_tensor->set_size(input_size_list.at(i));
  }

  if (inputs.size() != outer_inputs_.size()) {
    MS_LOG(ERROR) << "The inputs.size() should be equal to outer_inputs_.size(), but got " << inputs.size() << " vs "
                  << outer_inputs_.size();
    return false;
  }
  for (size_t i = 0; i < inputs.size(); i++) {
    auto &node_shape = node_shape_cache_[outer_inputs_[i]];
    node_shape.first.clear();
    (void)node_shape.first.emplace_back(inputs[i]->GetShapeVector());
    node_shape.second.clear();
    (void)node_shape.second.emplace_back(inputs[i]->GetDeviceShapeAdaptively());
  }

  for (auto &iter : kernel_args_map_) {
    if (!UpdateMem(iter.first->cast<CNodePtr>(), &(iter.second))) {
      return KRET_RESIZE_FAILED;
    }
  }

  workspace_size_list_ = mem_mng_->GetMemUse();
  return KRET_OK;
}

std::vector<AddressPtr> IntegratedKernelMod::GetAddressVector(const std::vector<size_t> &tensor_ids,
                                                              const std::vector<AddressPtr> &inputs,
                                                              const std::vector<AddressPtr> &workspaces,
                                                              const std::vector<AddressPtr> &outputs) {
  std::vector<AddressPtr> address_vec;
  address_vec.reserve(tensor_ids.size());
  for (auto id : tensor_ids) {
    auto iter = address_map_.find(id);
    if (iter != address_map_.end()) {
      address_vec.push_back(iter->second);
      continue;
    }

    const auto &tensor = mem_tensors_[id];
    MS_EXCEPTION_IF_NULL(tensor);

    AddressPtr new_address = nullptr;
    switch (tensor->type()) {
      case MemType::kInnerWorkspace: {
        auto [idx, offset] = mem_mng_->GetIdxAndOffset(tensor->offset());
        new_address =
          std::make_shared<Address>(static_cast<uint8_t *>(workspaces.at(idx)->addr) + offset, tensor->size());
      } break;
      case MemType::kInput:
        new_address = inputs.at(tensor->index());
        break;
      case MemType::kOutput:
        new_address = outputs.at(tensor->index());
        break;
      default:
        MS_LOG(EXCEPTION) << "Only support inner workspace, global input or output!";
    }

    (void)address_map_.emplace(id, new_address);
    address_vec.push_back(new_address);
  }

  return address_vec;
}

std::optional<AddressArgs> IntegratedKernelMod::GetLaunchArgs(const AnfNodePtr &kernel,
                                                              const std::vector<AddressPtr> &inputs,
                                                              const std::vector<AddressPtr> &workspaces,
                                                              const std::vector<AddressPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(kernel);
  auto iter = tensor_args_map_.find(kernel);
  if (iter == tensor_args_map_.end()) {
    MS_LOG(ERROR) << "Miss MemTensorArgs for " << kernel->fullname_with_scope() << "!";
    return std::nullopt;
  }
  const auto &args = iter->second;
  auto address_inputs = GetAddressVector(args.input_ids, inputs, workspaces, outputs);
  auto address_workspaces = GetAddressVector(args.workspace_ids, inputs, workspaces, outputs);
  auto address_outputs = GetAddressVector(args.output_ids, inputs, workspaces, outputs);

  return AddressArgs{address_inputs, address_workspaces, address_outputs};
}

bool IntegratedKernelMod::LaunchInnerKernel(const AnfNodePtr &kernel, const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &workspaces,
                                            const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr) {
  if (kernel == nullptr) {
    return false;
  }

  auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
  if (kernel_mod == nullptr) {
    MS_LOG(ERROR) << "Cannot get kernel mod for " << kernel->fullname_with_scope() << "!";
    return false;
  }

  auto optional_res = GetLaunchArgs(kernel, inputs, workspaces, outputs);
  if (!optional_res.has_value()) {
    return false;
  }
  auto [input_addr, workspace_addr, output_addr] = optional_res.value();
  MS_LOG(DEBUG) << "Address for " << kernel->fullname_with_scope()
                << PrintLaunchArgs(input_addr, workspace_addr, output_addr);

  auto res = kernel_mod->Launch(input_addr, workspace_addr, output_addr, stream_ptr);
  if (!res) {
    MS_LOG(ERROR) << "Launch kernel: " << kernel->fullname_with_scope() << " failed!!!!!";
    return false;
  }
  return true;
}

bool IntegratedKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                 const std::vector<kernel::AddressPtr> &workspaces,
                                 const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr) {
  MS_LOG(DEBUG) << "Launch Total address: " << PrintLaunchArgs(inputs, workspaces, outputs);
  for (const auto &element : kernel_args_map_) {
    const auto &kernel = element.first;
    if (!LaunchInnerKernel(kernel, inputs, workspaces, outputs, stream_ptr)) {
      return false;
    }
  }
  return true;
}

std::vector<KernelAttr> IntegratedKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {KernelAttr().AddSkipCheckAttr(true)};
  return support_list;
}
}  // namespace kernel
}  // namespace mindspore
