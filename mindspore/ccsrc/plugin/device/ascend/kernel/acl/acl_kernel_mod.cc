/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "runtime/rt.h"
#include "ir/tensor.h"
#include "include/common/utils/anfalgo.h"
#include "kernel/common_utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "runtime/device/kernel_runtime.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "utils/profile.h"

namespace mindspore {
namespace kernel {
namespace {
const char kNAttrName[] = "N";
std::map<std::pair<AnfNodePtr, size_t>, GeTensorDescPtr> desc_map;
}  // namespace

int AclKernelMod::UpdateInput(const AnfNodePtr &node, const runtime::OpRuntimeInfoPtr &node_op_runtime_info) {
  bool need_cache_input_names = node_op_runtime_info != nullptr && node_op_runtime_info->VaildAclInputCache();
  const auto &input_names = (need_cache_input_names) ? node_op_runtime_info->acl_runtime_info_->input_names()
                                                     : AclUtils::GetOpInputAnchorNames(node);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  input_size_list_.clear();
  input_size_list_.resize(input_names.size(), kSizeMax);
  if (input_names.size() != input_desc_list_.size()) {
    MS_LOG(EXCEPTION) << "Fail to update op input desc: " << node->fullname_with_scope()
                      << ", input names size: " << input_names.size()
                      << ", input_desc_list_ size: " << input_desc_list_.size();
  }

  //  auto& input_tensors = node_op_runtime_info->input_tensors();
  //  if (input_tensors.size() != 0) {
  //
  //  }

  for (size_t i = 0; i < input_num; ++i) {
    auto index = AclUtils::GetInputKernelIdxByGraphIdx(node, i);
    if (index < 0) {
      continue;
    }
    auto [input, idx] = common::AnfAlgo::GetPrevNodeOutput(node, i);
    auto op_runtime_info = input->user_data<runtime::OpRuntimeInfo>();

    ShapeVector ori_shape;
    std::string input_format;
    ShapeVector input_shape;
    TypeId input_type;
    size_t input_size = 0;

    if (op_runtime_info == nullptr) {
      input_type = AnfAlgo::GetOutputDeviceDataType(input, idx);
      input_shape = AnfAlgo::GetOutputDeviceShape(input, idx);
      input_format = AnfAlgo::GetOutputFormat(input, idx);
      ori_shape = common::AnfAlgo::GetOutputInferShape(input, idx);
      auto type_size = GetTypeByte(TypeIdToType(input_type));
      input_size = type_size * SizeOf(input_shape);
    } else {
      auto &output_tensor = op_runtime_info->output_tensor(idx);
      input_size = output_tensor.output_tensor_size;
      input_type = output_tensor.output_type;
      input_shape = output_tensor.output_device_shape;
      input_format = output_tensor.output_format;
      ori_shape = output_tensor.output_infer_shape;
    }

    if (IsDynamic(input_shape)) {
      MS_LOG(ERROR) << "Please check infer op shape before resize, error input index is:" << i;
      return 1;
    }
    input_size_list_[index] = (input_size == 0) ? kSizeMax : input_size;
    if (input_type == kMetaTypeNone) {
      continue;
    }
    auto iter = desc_map.find({input, idx});
    if (iter == desc_map.end()) {
      auto ori_format = IsOneOf3DFormat(input_format) ? kOpFormat_NCDHW : kOpFormat_DEFAULT;
      if (!opt::NeedInsertTransData(ori_shape, input_format)) {
        MS_LOG_DEBUG << "Set format of " << node->fullname_with_scope() << " to origin format";
        input_shape = ori_shape;
        input_format = ori_format;
      }
      AclUtils::UpdateShape(node, &ori_shape, &input_format);
      if (need_cache_input_names && input_desc_list_[index] != nullptr) {
        input_desc_list_[index]->SetShape(GeShape(input_shape));
        input_desc_list_[index]->SetOriginShape(GeShape(ori_shape));
        continue;
      }
      auto input_desc = GeOpConvertor::GetTensorDesc(input_shape, input_type, input_format, ori_shape, ori_format);
      MS_EXCEPTION_IF_NULL(input_desc);
      input_desc_list_[index] = input_desc;
    } else {
      input_desc_list_[index] = iter->second;
    }
  }
  return 0;
}

void AclKernelMod::UpdateOutput(const AnfNodePtr &node, const runtime::OpRuntimeInfoPtr &node_op_runtime_info) {
  bool node_acl_runtime_info_legal = node_op_runtime_info != nullptr &&
                                     node_op_runtime_info->acl_runtime_info_ != nullptr &&
                                     node_op_runtime_info->acl_runtime_info_->use();
  size_t output_num = AnfAlgo::GetOutputTensorNum(node);
  const auto &output_names =
    (node_acl_runtime_info_legal && !node_op_runtime_info->acl_runtime_info_->is_dynamic_output_size())
      ? node_op_runtime_info->acl_runtime_info_->output_names()
      : AclUtils::GetOpOutputAnchorNames(node);
  if (output_names.size() != output_desc_list_.size()) {
    MS_LOG(EXCEPTION) << "Fail to update op output desc: " << node->fullname_with_scope()
                      << ", output names size: " << output_names.size()
                      << ", output_desc_list_ size: " << output_desc_list_.size();
  }
  for (size_t i = 0; i < output_num; ++i) {
    auto index = AclUtils::GetOutputKernelIdxByGraphIdx(node, i);
    if (index < 0) {
      continue;
    }
    TypeId output_type;
    ShapeVector ori_shape;
    ShapeVector output_shape;
    std::string output_format;

    if (node_op_runtime_info == nullptr) {
      output_type = AnfAlgo::GetOutputDeviceDataType(node, i);
      ori_shape = common::AnfAlgo::GetOutputInferShape(node, i);
      output_shape = AnfAlgo::GetOutputDeviceShape(node, i);
      output_format = AnfAlgo::GetOutputFormat(node, i);
    } else {
      auto &output_tensor = node_op_runtime_info->output_tensor(i);
      output_type = output_tensor.output_type;
      ori_shape = output_tensor.output_infer_shape;
      output_shape = output_tensor.output_device_shape;
      output_format = output_tensor.output_format;
    }

    auto ori_format = IsOneOf3DFormat(output_format) ? kOpFormat_NCDHW : kOpFormat_DEFAULT;
    if (!opt::NeedInsertTransData(ori_shape, output_format)) {
      MS_LOG_DEBUG << "Set format of " << node->fullname_with_scope() << " to origin format";
      output_shape = ori_shape;
      output_format = ori_format;
    }
    AclUtils::UpdateShape(node, &ori_shape, &output_format);
    if (node_acl_runtime_info_legal && !node_op_runtime_info->acl_runtime_info_->is_dynamic_output_size() &&
        output_desc_list_[index] != nullptr) {
      output_desc_list_[index]->SetShape(GeShape(output_shape));
      output_desc_list_[index]->SetOriginShape(GeShape(ori_shape));
    } else {
      auto output_desc = GeOpConvertor::GetTensorDesc(output_shape, output_type, output_format, ori_shape, ori_format);
      MS_EXCEPTION_IF_NULL(output_desc);
      output_desc_list_[index] = output_desc;
    }
    if (node_op_runtime_info != nullptr) {
      desc_map[{node, i}] = output_desc_list_[index];
    }
  }
}

int AclKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                         const std::vector<KernelTensorPtr> &outputs,
                         const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  auto time_0 = mindspore::GetCurrentUSec();

  auto node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  auto a0 = mindspore::GetCurrentUSec();
  auto node_op_runtime_info = node->user_data<runtime::OpRuntimeInfo>();
  // init acl runtime info
  if (node_op_runtime_info != nullptr && node_op_runtime_info->acl_runtime_info_ != nullptr &&
      !node_op_runtime_info->acl_runtime_info_->use()) {
    node_op_runtime_info->acl_runtime_info_->SetUse(true);
    const auto &dynamic_input_names = GeOpConvertor::GetAclDynamicInputNames(node);
    const auto &dynamic_output_names = GeOpConvertor::GetAclDynamicOutputNames(node);
    node_op_runtime_info->acl_runtime_info_->SetIsDynamicInputSize(!dynamic_input_names.empty());
    node_op_runtime_info->acl_runtime_info_->SetIsDynamicOutputSize(!dynamic_output_names.empty());
    if (dynamic_input_names.empty()) {
      node_op_runtime_info->acl_runtime_info_->SetInputNames(AclUtils::GetOpInputAnchorNames(node));
    }
    if (dynamic_output_names.empty()) {
      node_op_runtime_info->acl_runtime_info_->SetOutputNames(AclUtils::GetOpOutputAnchorNames(node));
    }
  }
  auto a1 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("wyc resize stage 0: ", a1 - a0);

  // Update input size list & input desc list
  auto ret = UpdateInput(node, node_op_runtime_info);
  if (ret != 0) {
    return ret;
  }
  auto a2 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("wyc resize stage 1: ", a2 - a1);

  // Resize & Update output size list
  AscendKernelMod::UpdateOutputSizeList();
  auto a3 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("wyc resize stage 2: ", a3 - a2);

  // Update Output desc list
  UpdateOutput(node, node_op_runtime_info);
  auto a4 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("wyc resize stage 3: ", a4 - a3);

  auto time_1 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("AclKernelMod::Resize: ", time_1 - time_0);

  return 0;
}

void AclKernelMod::UpdateReduceAxisAttr(const AnfNodePtr &node) {
  if (!common::AnfAlgo::IsReduceOp(op_type_)) {
    return;
  }
  auto cnode = node->cast<CNodePtr>();
  if (!common::AnfAlgo::HasNodeAttr(kAttrAxis, cnode)) {
    return;
  }
  opt::NormalizeReduceAttrAxis(cnode);
}

void AclKernelMod::ProcessAttribute(const std::shared_ptr<AclOpDesc> &op_desc_ptr,
                                    const std::vector<string> &input_names) {
  auto node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  const auto &attr_to_input_maps = GeOpConvertor::GetNeedAddInput(node, true);
  UpdateReduceAxisAttr(node);
  auto attr_list = GeOpConvertor::GetAttrAndValue(node, true);
  for (auto &[attr_name, value] : attr_list) {
    if (value == nullptr) {
      MS_LOG(INFO) << "Current node's attr [" << attr_name << "] is nullptr";
      continue;
    }
    if (attr_to_input_maps.count(attr_name) != 0) {
      auto to_input_name = attr_to_input_maps.at(attr_name);
      auto iter = std::find(input_names.begin(), input_names.end(), to_input_name);
      if (iter == input_names.end()) {
        MS_LOG(EXCEPTION) << "Error input name!" << to_input_name;
      }
      op_desc_ptr->ProcessAclAttrs(attr_name, value, SET_ACL_INPUT);
      continue;
    }
    op_desc_ptr->ProcessAclAttrs(attr_name, value, SET_ACL_ATTR);
  }
}

bool AclKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto time_0 = mindspore::GetCurrentUSec();
  if (stream_ptr == nullptr) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr.";
    return false;
  }
  auto node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  auto node_op_runtime_info = node->user_data<runtime::OpRuntimeInfo>();
  bool node_acl_runtime_info_legal = node_op_runtime_info != nullptr &&
                                     node_op_runtime_info->acl_runtime_info_ != nullptr &&
                                     node_op_runtime_info->acl_runtime_info_->use();
  const auto &input_names =
    (node_acl_runtime_info_legal && !node_op_runtime_info->acl_runtime_info_->is_dynamic_input_size())
      ? node_op_runtime_info->acl_runtime_info_->input_names()
      : AclUtils::GetOpInputAnchorNames(node);
  const auto &output_names =
    (node_acl_runtime_info_legal && !node_op_runtime_info->acl_runtime_info_->is_dynamic_output_size())
      ? node_op_runtime_info->acl_runtime_info_->output_names()
      : AclUtils::GetOpOutputAnchorNames(node);

  if (acl_op_desc_ == nullptr) {
    acl_op_desc_ = std::make_shared<AclOpDesc>(node);
  }
  MS_EXCEPTION_IF_NULL(acl_op_desc_);
  auto acl_op_time_0 = mindspore::GetCurrentUSec();
  acl_op_desc_->Init(op_type_);
  auto acl_op_time_1 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("acl Init time: ", acl_op_time_1 - acl_op_time_0);

  acl_op_desc_->AddTensorDesc(input_desc_list_, output_desc_list_, input_names, output_names);
  auto acl_op_time_2 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("acl AddTensorDesc time: ", acl_op_time_2 - acl_op_time_1);

  acl_op_desc_->AddDataBuf(inputs, input_size_list_, outputs, output_size_list_, input_names, output_names);
  auto acl_op_time_3 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("acl AddDataBuf time: ", acl_op_time_3 - acl_op_time_2);

  ProcessAttribute(acl_op_desc_, input_names);
  auto acl_op_time_4 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("acl ProcessAttribute time: ", acl_op_time_4 - acl_op_time_3);

  acl_op_desc_->ClearNullTensor();
  auto acl_op_time_5 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("acl ClearNullTensor time: ", acl_op_time_5 - acl_op_time_4);

  // cppcheck-suppress unreadVariable
  auto lock = device::KernelRuntime::LockRuntime(stream_ptr);
  // Current enable binary->fuzz->stable mode.
  auto set_compile_flag = ACL_SUCCESS;
  if (is_dynamic_) {
    set_compile_flag = aclopSetCompileFlag(ACL_OP_COMPILE_FUZZ);
  } else {
    set_compile_flag = aclopSetCompileFlag(ACL_OP_COMPILE_DEFAULT);
  }
  if (set_compile_flag != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Acl set compile mode failed! op_name is " << op_type_ << " and error flag is "
                  << set_compile_flag;
    return false;
  }

  MS_LOG(DEBUG) << "Start aclopCompileAndExecute of node: " << node->fullname_with_scope() << " op_type_:" << op_type_;
  if (acl_op_desc_->exec_input_tensor_desc().size() != acl_op_desc_->exec_input_tensor_data().size()) {
    MS_LOG(ERROR) << "For input, the size of tensor_desc and tensor_data is inconsistent! node: "
                  << node->fullname_with_scope();
    return false;
  }
  if (acl_op_desc_->exec_output_tensor_desc().size() != acl_op_desc_->exec_output_tensor_data().size()) {
    MS_LOG(ERROR) << "For output, the size of tensor_desc and tensor_data is inconsistent! node: "
                  << node->fullname_with_scope();
    return false;
  }
  auto acl_time_0 = mindspore::GetCurrentUSec();
  bool ret =
    aclopCompileAndExecute(const_cast<char *>(op_type_.c_str()), acl_op_desc_->exec_input_tensor_desc().size(),
                           acl_op_desc_->exec_input_tensor_desc().data(), acl_op_desc_->exec_input_tensor_data().data(),
                           acl_op_desc_->exec_output_tensor_desc().size(), acl_op_desc_->exec_output_tensor_desc().data(),
                           acl_op_desc_->exec_output_tensor_data().data(), acl_op_desc_->acl_attr(), ACL_ENGINE_SYS,
                           ACL_COMPILE_SYS, nullptr, stream_ptr);
  auto acl_time_1 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("aclopCompileAndExecute time: ", acl_time_1 - acl_time_0);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Acl compile and execute failed, node:" << node->fullname_with_scope();
    return false;
  }

  MS_LOG(DEBUG) << "Success launch of node: " << node->fullname_with_scope();
  auto time_1 = mindspore::GetCurrentUSec();
  MsProfile::StatTime("AclKernelMod::Launch: ", time_1 - time_0);
  return true;
}

std::vector<TaskInfoPtr> AclKernelMod::GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                               const std::vector<AddressPtr> &, uint32_t) {
  return {};
}

void AclKernelMod::SyncData() {}
}  // namespace kernel
}  // namespace mindspore
