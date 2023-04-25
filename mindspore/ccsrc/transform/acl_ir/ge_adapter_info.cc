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

#include "transform/acl_ir/ge_adapter_info.h"

#include <utility>
#include <vector>
#include "include/transform/graph_ir/utils.h"
#include "transform/graph_ir/transform_util.h"
#include "graph/operator_factory.h"
#include "graph/utils/op_desc_utils.h"

namespace mindspore {
namespace transform {
void GeAdapterInfo::GetOpType() { info_.op_type = std::move(adapter_->getOpType()); }

bool GeAdapterInfo::IsDynamicInput(size_t idx) { return adapter_->IsDynInputOp(idx); }

void GeAdapterInfo::GetAclInputsAndOutputs() {
  auto op_type = adapter_->getOpType();
  auto op = ge::OperatorFactory::CreateOperator("temp", op_type.c_str());
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  if (op_desc == nullptr) {
    MS_LOG(EXCEPTION) << "Failed to construct operator from type " << info_.op_type;
  }
  GetAclInputIndicesMap(op_desc);
  GetAclOutputIndicesMap(op_desc);
}

void GeAdapterInfo::GetAclInputIndicesMap(::ge::OpDesc::OpDescPtr op_desc) {
  GenAclInputIndicesMap(op_desc, adapter_->getInputMap());
  GenAclInputIndicesMap(op_desc, adapter_->getDynInputMap());
  if (adapter_->getInputMap().empty() && adapter_->getDynInputMap().empty()) {
    info_.input_mapping_flags |= GeTensorInfo::kEmptyInput;
  }
#ifdef DEBUG_ACL
  // TODO(fanrui): TO BE DELETED
  std::ostringstream oss;
  oss << "GE " << info_.op_type << "'s input map(MindSpore -> GE):";
  for (const auto &[k, v] : info_.input_idx_ms2ge) {
    oss << " [" << k << " -> " << v.index << "{" << v.type << "," << std::boolalpha << v.is_after_dynamic << "}]";
  }
  MS_LOG(WARNING) << oss.str();
#endif
}

void GeAdapterInfo::GetAclOutputIndicesMap(::ge::OpDesc::OpDescPtr op_desc) {
  GenAclOutputIndicesMap(op_desc, adapter_->getOutputMap());
  GenAclOutputIndicesMap(op_desc, adapter_->getDynOutputMap());
  if (adapter_->getOutputMap().empty() && adapter_->getDynOutputMap().empty()) {
    info_.output_mapping_flags |= GeTensorInfo::kEmptyOutput;
  }
#ifdef DEBUG_ACL
  // TODO(fanrui): TO BE DELETED
  std::ostringstream oss;
  oss << "GE " << info_.op_type << "'s output map(MindSpore -> GE):";
  for (const auto &[k, v] : info_.output_idx_ms2ge) {
    oss << " [" << k << " -> " << v.index << "{" << v.type << "," << std::boolalpha << v.is_after_dynamic << "}]";
  }
  MS_LOG(WARNING) << oss.str();
#endif
}

void GeAdapterInfo::GetAclInputNames() {
  std::map<int, std::string> input_names;
  for (const auto &[k, v] : adapter_->getInputMap()) {
    input_names.emplace(k - 1, v.name);
  }
  // dynamic input
  for (const auto &[k, v] : adapter_->getDynInputMap()) {
    input_names.emplace(k - 1, v.name);
  }
  info_.input_names = std::move(input_names);
}

void GeAdapterInfo::GetAclOutputNames() {
  std::map<int, std::string> output_names;
  for (const auto &[k, v] : adapter_->getOutputMap()) {
    output_names.emplace(k, v.name);
  }

  // dynamic output
  for (const auto &[k, v] : adapter_->getDynOutputMap()) {
    output_names.emplace(k, v.name);
  }
  info_.output_names = std::move(output_names);
}

void GeAdapterInfo::GetInputSupportedDataType() {
  info_.input_supported_dtypes.clear();
  for (const auto &[k, v] : adapter_->getInputMap()) {
    info_.input_supported_dtypes.emplace(k - 1, v.supported_dtypes);
  }
  for (const auto &[k, v] : adapter_->getDynInputMap()) {
    info_.input_supported_dtypes.emplace(k - 1, v.supported_dtypes);
  }
}

void GeAdapterInfo::GetOutputSupportedDataType() {
  info_.output_supported_dtypes.clear();
  for (const auto &[k, v] : adapter_->getOutputMap()) {
    info_.output_supported_dtypes.emplace(k, v.supported_dtypes);
  }
  for (const auto &[k, v] : adapter_->getDynOutputMap()) {
    info_.output_supported_dtypes.emplace(k, v.supported_dtypes);
  }
}

const std::string GeAdapterInfo::GetAttrNameByMsInputIndex(const uint32_t &input_idx) {
  auto iter = info_.input_attr_map.find(input_idx);
  if (iter == info_.input_attr_map.end()) {
    MS_LOG(EXCEPTION) << "failed to find attr for primitive " << info_.op_type << " from input index " << input_idx;
  }
  return iter->second;
}

const std::string GeAdapterInfo::GetAttrNameByMsAttrName(const std::string &ms_attr_name) {
  auto iter = info_.attr_map.find(ms_attr_name);
  if (iter == info_.attr_map.end()) {
    return "";
  }
  return iter->second;
}

void GeAdapterInfo::GetGeAttrValueByMsAttrValue(const std::string &attr_name, const ValuePtr &ms_value,
                                                ValuePtr &ge_value) {
  int ret = 0;
  if (ms_value != nullptr) {
    ret = adapter_->setAttr(attr_name, ms_value);
    if (ret != 0) {
      MS_LOG(EXCEPTION) << "failed to set attr:" << attr_name << " for primitive " << info_.op_type;
    }
  }

  ret = adapter_->getAttr(attr_name, ge_value);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "failed to get attr:" << attr_name << " for primitive " << info_.op_type;
  }
}

void GeAdapterInfo::GetGeAttrValueByMsInputValue(const uint32_t &input_idx, const ValuePtr &ms_value,
                                                 ValuePtr &ge_value) {
  int ret = 0;
  ret = adapter_->setAttr(input_idx, ms_value);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "failed to set attr from input[" << input_idx << "] for primitive " << info_.op_type;
  }
  ret = adapter_->getAttr(input_idx, ge_value);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "failed to get attr from input[" << input_idx << "] for primitive " << info_.op_type;
  }
}

void GeAdapterInfo::GetAttrMap() {
  info_.attr_map.clear();
  for (const auto &[k, v] : adapter_->getAttrMap()) {
    info_.attr_map.emplace(k, v.name);
  }
}

void GeAdapterInfo::GetInputToAttrMap() {
  info_.input_attr_map.clear();
  for (const auto &[k, v] : adapter_->getInputAttrMap()) {
    info_.input_attr_map.emplace(k - 1, v.name);
  }
}

void GeAdapterInfo::GetAttrToInputMap() {
  auto attr_input_map = adapter_->getAttrInputMap();
  auto input_map = adapter_->getInputMap();
  for (const auto &[ms_attr_name, ge_input_name] : attr_input_map) {
    auto iter = std::find_if(input_map.begin(), input_map.end(),
                             [&ge_input_name](const auto &desc) { return desc.second.name == ge_input_name; });
    if (iter == input_map.end()) {
      MS_LOG(EXCEPTION) << "Error adapter register of" << ms_attr_name << " and " << ge_input_name
                        << ", type: " << adapter_->getOpType();
    }
    (void)info_.attr_input_map.emplace(IntToSize(iter->first - 1), ms_attr_name);
  }
}

void GeAdapterInfo::InitInfo() {
  GetOpType();

  GetInputSupportedDataType();
  GetOutputSupportedDataType();

  GetAttrMap();
  GetInputToAttrMap();
  GetAttrToInputMap();

  GetAclInputsAndOutputs();
  GetAclInputNames();
  GetAclOutputNames();
  MS_LOG(INFO) << "INIT INFO:" << info_.op_type << " -- " << info_.input_supported_dtypes[0] << " --- "
               << info_.output_supported_dtypes[0];
}

GeAdapterManager &GeAdapterManager::GetInstance() {
  static GeAdapterManager instance;
  return instance;
}

GeAdapterInfoPtr GeAdapterManager::GetInfo(const std::string &prim_name, bool is_training = true) {
  auto iter = op_cache_.find(prim_name);
  if (iter != op_cache_.end()) {
    return iter->second;
  }

  OpAdapterPtr adpt = FindAdapter(prim_name, is_training);
  if (adpt == nullptr) {
    MS_LOG(WARNING) << "The current name '" << prim_name << "' needs to add adapter.";
    return nullptr;
  }
  if (prim_name != adpt->getOpType()) {
    MS_LOG(WARNING) << "Note: primitive name is difference with adapter: prim name: " << prim_name
                    << ", ge name: " << adpt->getOpType();
  }
  auto info_ptr = std::make_shared<GeAdapterInfo>(adpt);
  info_ptr->InitInfo();
  op_cache_[prim_name] = info_ptr;
  return info_ptr;
}
}  // namespace transform
}  // namespace mindspore
