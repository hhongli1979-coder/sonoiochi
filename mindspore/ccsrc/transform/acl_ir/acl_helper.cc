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

#include "transform/acl_ir/acl_helper.h"

#include "include/common/utils/utils.h"
#include "include/transform/graph_ir/types.h"
#include "include/api/data_type.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "runtime/device/ms_device_shape_transfer.h"
#include "transform/acl_ir/ge_adapter_info.h"
#include "transform/acl_ir/acl_adapter_info.h"

namespace mindspore {
namespace transform {
namespace {
static const HashMap<GeDataType, TypeId> kGeTypeToMsType = {{GeDataType::DT_BOOL, kNumberTypeBool},
                                                            {GeDataType::DT_INT8, kNumberTypeInt8},
                                                            {GeDataType::DT_INT16, kNumberTypeInt16},
                                                            {GeDataType::DT_INT32, kNumberTypeInt32},
                                                            {GeDataType::DT_INT64, kNumberTypeInt64},
                                                            {GeDataType::DT_UINT8, kNumberTypeUInt8},
                                                            {GeDataType::DT_UINT16, kNumberTypeUInt16},
                                                            {GeDataType::DT_UINT32, kNumberTypeUInt32},
                                                            {GeDataType::DT_UINT64, kNumberTypeUInt64},
                                                            {GeDataType::DT_FLOAT16, kNumberTypeFloat16},
                                                            {GeDataType::DT_FLOAT, kNumberTypeFloat32},
                                                            {GeDataType::DT_DOUBLE, kNumberTypeFloat64},
                                                            {GeDataType::DT_STRING, kObjectTypeString},
                                                            {GeDataType::DT_COMPLEX64, kNumberTypeComplex64},
                                                            {GeDataType::DT_COMPLEX128, kNumberTypeComplex128}};

TypeId ConvertGeType(GeDataType type) {
  if (kGeTypeToMsType.count(type) != 0) {
    return kGeTypeToMsType.at(type);
  }
  return kTypeUnknown;
}
}  // namespace

KernelType AclHelper::GetKernelInfoFromGe(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  std::string name = GetCNodeFuncName(cnode);
  auto info = GeAdapterManager::GetInstance().GetInfo(name, true);
  if (info == nullptr) {
    MS_LOG(WARNING) << "Unsupported op type on acl, node name: " << node->fullname_with_scope();
    return UNKNOWN_KERNEL_TYPE;
  }
  auto input_idx = info->input_idx();
  std::map<size_t, bool> placeholder_info;
  if (AclAdapterManager::GetInstance().CheckAclAdapter(name)) {
    auto acl_adapter_info = AclAdapterManager::GetInstance().GetOpInfo(name);
    placeholder_info = acl_adapter_info.input_placeholders();
  }

  auto input_supported_dtypes = info->input_supported_dtypes();
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  for (size_t i = 0; i < input_num; ++i) {
    MS_LOG(WARNING) << "XXX input:" << i << " ---" << input_supported_dtypes[i];
    auto base_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, i);
    auto ge_idx = input_idx[i];
    bool is_placeholder = false;
    auto iter = placeholder_info.find(ge_idx);
    if (iter != placeholder_info.end()) {
      is_placeholder = iter->second;
    }
    if (!std::any_of(
          input_supported_dtypes[i].begin(), input_supported_dtypes[i].end(),
          [base_type, is_placeholder](const ::ge::DataType ge_type) { return ConvertGeType(ge_type) == base_type; })) {
      if (base_type == kMetaTypeNone && is_placeholder) {
        MS_LOG(WARNING) << "Input is a placeholder, continue!";
        continue;
      }
      MS_LOG(WARNING) << "Unsupported input dtype:" << TypeIdLabel(base_type)
                      << " of node:" << node->fullname_with_scope();
      return UNKNOWN_KERNEL_TYPE;
    }
  }

  auto output_supported_dtypes = info->output_supported_dtypes();
  size_t output_num = AnfUtils::GetOutputTensorNum(node);
  for (size_t i = 0; i < output_num; ++i) {
    auto base_type = common::AnfAlgo::GetOutputInferDataType(node, i);
    // TODO(XXX): REMOVE
    MS_LOG(WARNING) << "XXX output:" << i << " ---" << output_supported_dtypes[i];
    if (!std::any_of(output_supported_dtypes[i].begin(), output_supported_dtypes[i].end(),
                     [base_type](const ::ge::DataType ge_type) { return ConvertGeType(ge_type) == base_type; })) {
      MS_LOG(WARNING) << "Unsupported output dtype:" << TypeIdLabel(base_type)
                      << " of node:" << node->fullname_with_scope();
      return UNKNOWN_KERNEL_TYPE;
    }
  }

  // TODO(XXX): Return supported format from adapter.

  return ACL_KERNEL;
}

bool AclHelper::IsDataTypeSupportedInGe(const std::string &op_name, const TypeId &ms_type, int idx, bool is_input) {
  auto ge_info = GeAdapterManager::GetInstance().GetInfo(op_name, true);
  if (ge_info == nullptr) {
    MS_LOG(INFO) << "Unsupported op type in acl, op type: " << op_name;
    return false;
  }
  auto ge_types = is_input ? ge_info->input_supported_dtypes() : ge_info->output_supported_dtypes();
  return std::any_of(ge_types[idx].begin(), ge_types[idx].end(),
                     [ms_type](const ::ge::DataType ge_type) { return ConvertGeType(ge_type) == ms_type; });
}

void AclHelper::GetValidKernelBuildInfo(const AnfNodePtr &node, std::vector<std::string> *input_formats,
                                        std::vector<std::string> *output_formats,
                                        std::vector<std::string> *input_reshape_types,
                                        std::vector<std::string> *output_reshape_types) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(input_formats);
  MS_EXCEPTION_IF_NULL(output_formats);
  MS_EXCEPTION_IF_NULL(input_reshape_types);
  MS_EXCEPTION_IF_NULL(output_reshape_types);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  std::string name = GetCNodeFuncName(cnode);
  auto info = GeAdapterManager::GetInstance().GetInfo(name, true);
  auto op_type = info->op_type();

  input_formats->clear();
  output_formats->clear();
  input_reshape_types->clear();
  output_reshape_types->clear();
  // TODO(fanrui): Get index from ge_adapter.
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  size_t output_num = AnfUtils::GetOutputTensorNum(node);
  input_formats->assign(input_num, kOpFormat_DEFAULT);
  output_formats->assign(output_num, kOpFormat_DEFAULT);
  input_reshape_types->assign(input_num, "");
  output_reshape_types->assign(output_num, "");

  if (!AclAdapterManager::GetInstance().CheckAclAdapter(op_type)) {
    return;
  }

  auto acl_info = AclAdapterManager::GetInstance().GetOpInfo(op_type);
  auto input_info = acl_info.inputs();
  auto input_idx = info->input_idx();
  for (size_t i = 0; i < input_num; ++i) {
    auto ge_idx = input_idx[i];
    if (!input_info.empty() && ge_idx >= input_info.size()) {
      MS_LOG(EXCEPTION) << "Please check acl adapter of " << op_type;
    }
    AclSpecialInfo special_info;
    if (!input_info.empty()) {
      special_info = input_info.at(ge_idx);
    }
    if (!special_info.dev_format.empty()) {
      auto input_format = AnfAlgo::GetPrevNodeOutputFormat(node, i);
      auto iter = std::find(special_info.dev_format.begin(), special_info.dev_format.end(), input_format);
      if (iter != special_info.dev_format.end()) {
        input_formats->at(i) = input_format;
      } else {
        // If unmatch, use first format;
        input_formats->at(i) = special_info.dev_format[0];
      }
    }
    if (!special_info.reshape_type.empty()) {
      input_reshape_types->at(i) = special_info.reshape_type;
    }
  }

  auto output_info = acl_info.outputs();
  auto output_idx = info->output_idx();
  for (size_t i = 0; i < output_num; ++i) {
    auto ge_idx = output_idx[i];
    if (!output_info.empty() && ge_idx >= output_info.size()) {
      MS_LOG(EXCEPTION) << "Please check acl adapter of " << op_type;
    }
    AclSpecialInfo special_info;
    if (!input_info.empty()) {
      special_info = output_info.at(ge_idx);
    }
    if (!special_info.dev_format.empty()) {
      std::string output_format;
      if (AnfAlgo::GetSelectKernelBuildInfo(node) == nullptr) {
        output_format = kOpFormat_DEFAULT;
      } else {
        output_format = AnfAlgo::GetOutputFormat(node, i);
      }
      auto iter = std::find(special_info.dev_format.begin(), special_info.dev_format.end(), output_format);
      if (iter != special_info.dev_format.end()) {
        output_formats->at(i) = output_format;
      } else {
        // If unmatch, use first format;
        output_formats->at(i) = special_info.dev_format[0];
      }
    }
    if (!special_info.reshape_type.empty()) {
      output_reshape_types->at(i) = special_info.reshape_type;
    }
  }
}

std::string AclHelper::ConvertOriginShapeAndFormat(const AnfNodePtr &node, size_t idx, bool is_input,
                                                   ShapeVector *shape) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(shape);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  std::string name = GetCNodeFuncName(cnode);
  auto info = GeAdapterManager::GetInstance().GetInfo(name, true);
  auto op_type = info->op_type();
  std::string default_format = (shape->size() == kDim4) ? kOpFormat_NCHW : kOpFormat_DEFAULT;
  if (!AclAdapterManager::GetInstance().CheckAclAdapter(op_type)) {
    return default_format;
  }

  auto acl_info = AclAdapterManager::GetInstance().GetOpInfo(op_type);
  auto info_list = is_input ? acl_info.inputs() : acl_info.outputs();
  auto idx_list = is_input ? info->input_idx() : info->output_idx();
  if (idx >= idx_list.size()) {
    MS_LOG(EXCEPTION) << "Please check acl adapter of " << op_type << " and set index " << idx;
  }
  AclSpecialInfo special_info;
  if (!info_list.empty()) {
    special_info = info_list.at(idx_list[idx]);
  }
  if (!special_info.ori_format.empty()) {
    auto iter = std::find(special_info.ori_format.begin(), special_info.ori_format.end(), default_format);
    if (iter != special_info.ori_format.end()) {
      return default_format;
    }
    if (default_format == kOpFormat_DEFAULT) {
      *shape = trans::PaddingShape(*shape, kOpFormat_NCHW, special_info.reshape_type);
      return kOpFormat_NCHW;
    }
    return kOpFormat_DEFAULT;
  }
  return default_format;
}
}  // namespace transform
}  // namespace mindspore
