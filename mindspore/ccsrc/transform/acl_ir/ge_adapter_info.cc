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

namespace mindspore {
namespace transform {
void GeAdapterInfo::GetAttrAndValue() { info_.attr_value = adapter_->GetOpAttrList(); }

void GeAdapterInfo::GetOpType() { info_.op_type = std::move(adapter_->getOpType()); }

void GeAdapterInfo::GetNeedAddInput() { info_.attr_input_map = std::move(adapter_->getAttrInputMap()); }

bool GeAdapterInfo::IsDynamicInput(size_t idx) { return adapter_->IsDynInputOp(idx); }

void GeAdapterInfo::GetAclInputNames() {
  std::map<int, std::string> input_names;
  for (const auto &[k, v] : adapter_->getInputMap()) {
    input_names.emplace(k, v.name);
  }
  // dynamic input
  for (const auto &[k, v] : adapter_->getDynInputMap()) {
    input_names.emplace(k, v.name);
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

void GeAdapterInfo::GetAclDynamicInputNames() {
  std::map<int, std::string> dyn_input_names;
  for (const auto &[k, v] : adapter_->getDynInputMap()) {
    dyn_input_names.emplace(k, v.name);
  }
  info_.dyn_input_names = std::move(dyn_input_names);
}

void GeAdapterInfo::GetAclDynamicOutputNames() {
  std::map<int, std::string> dyn_output_names;
  for (const auto &[k, v] : adapter_->getDynOutputMap()) {
    dyn_output_names.emplace(k, v.name);
  }
  info_.dyn_output_names = std::move(dyn_output_names);
}

void GeAdapterInfo::GetInputIdx() {
  info_.input_idx.clear();
  for (const auto &[k, v] : adapter_->getInputMap()) {
    info_.input_idx.emplace(k - 1, v.index);
  }
}

void GeAdapterInfo::GetOutputIdx() {
  info_.output_idx.clear();
  for (const auto &[k, v] : adapter_->getOutputMap()) {
    info_.output_idx.emplace(k, v.index);
  }
}

void GeAdapterInfo::GetInputSupportedDataType() {
  info_.input_supported_dtypes.clear();
  for (const auto &[k, v] : adapter_->getInputMap()) {
    info_.input_supported_dtypes.emplace(k - 1, v.supported_dtypes);
  }
}

void GeAdapterInfo::GetOutputSupportedDataType() {
  info_.output_supported_dtypes.clear();
  for (const auto &[k, v] : adapter_->getOutputMap()) {
    info_.output_supported_dtypes.emplace(k, v.supported_dtypes);
  }
}

const std::string GeAdapterInfo::GetAttrNameByMsInputIndex(const int &input_idx) {
  auto iter = info_.input_attr_map.find(input_idx);
  if (iter == info_.input_attr_map.end()) {
    MS_LOG(EXCEPTION) << "failed to find attr for primitive " << info_.op_type << " from input index " << input_idx;
  }
  return iter->second;
}

const std::string GeAdapterInfo::GetAttrNameByMsAttrName(const std::string &ms_attr_name) {
  auto iter = info_.attr_map.find(ms_attr_name);
  if (iter == info_.attr_map.end()) {
    MS_LOG(EXCEPTION) << "failed to find attr for primitive " << info_.op_type << " from ms attr " << ms_attr_name;
  }
  return iter->second;
}

void GeAdapterInfo::GetAttrMap() {
  info_.attr_map.clear();
  for (const auto &[k, v] : adapter_->getAttrMap()) {
    info_.attr_map.emplace(k, v.name);
  }
}

void GeAdapterInfo::GetInputAttrMap() {
  info_.input_attr_map.clear();
  for (const auto &[k, v] : adapter_->getInputAttrMap()) {
    info_.input_attr_map.emplace(k, v.name);
  }
}

void GeAdapterInfo::InitInfo() {
  GetAttrAndValue();
  GetOpType();

  GetInputIdx();
  GetOutputIdx();

  GetInputSupportedDataType();
  GetOutputSupportedDataType();

  GetAttrMap();
  GetInputAttrMap();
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
  auto info_ptr = std::make_shared<GeAdapterInfo>(adpt);
  info_ptr->InitInfo();
  op_cache_[prim_name] = info_ptr;
  return info_ptr;
}
}  // namespace transform
}  // namespace mindspore
