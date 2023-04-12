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

#include "include/transform/graph_ir/types.h"
#include "include/api/data_type.h"
#include "transform/acl_ir/ge_adapter_info.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/anf_runtime_algorithm.h"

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
  std::string name = GetCNodeFuncName(cnode);
  auto info = GeAdapterManager::GetInstance().GetInfo(name, true);
  if (info == nullptr) {
    MS_LOG(INFO) << "Unsupported op type on acl, node name: " << node->fullname_with_scope();
    return UNKNOWN_KERNEL_TYPE;
  }

  auto input_supported_dtypes = info->input_supported_dtypes();
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  for (size_t i = 0; i < input_num; ++i) {
    auto [input, idx] = common::AnfAlgo::GetPrevNodeOutput(node, i);
    auto base_type = common::AnfAlgo::GetOutputInferDataType(input, idx);
    MS_LOG(INFO) << "XXX input:" << i << " ---" << input_supported_dtypes[i];
    if (!std::any_of(input_supported_dtypes[i].begin(), input_supported_dtypes[i].end(),
                     [base_type](const ::ge::DataType ge_type) { return ConvertGeType(ge_type) == base_type; })) {
      MS_LOG(INFO) << "Unsupported input dtype:" << TypeIdLabel(base_type);
      return UNKNOWN_KERNEL_TYPE;
    }
  }

  auto output_supported_dtypes = info->output_supported_dtypes();
  size_t output_num = AnfUtils::GetOutputTensorNum(node);
  for (size_t i = 0; i < output_num; ++i) {
    auto base_type = common::AnfAlgo::GetOutputInferDataType(node, i);
    // TODO(XXX): REMOVE
    MS_LOG(INFO) << "XXX output:" << i << " ---" << output_supported_dtypes[i];
    if (!std::any_of(output_supported_dtypes[i].begin(), output_supported_dtypes[i].end(),
                     [base_type](const ::ge::DataType ge_type) { return ConvertGeType(ge_type) == base_type; })) {
      MS_LOG(INFO) << "Unsupported output dtype:" << base_type;
      return UNKNOWN_KERNEL_TYPE;
    }
  }

  // TODO(XXX): Return supported format from adapter.

  return ACL_KERNEL;
}
}  // namespace transform
}  // namespace mindspore
