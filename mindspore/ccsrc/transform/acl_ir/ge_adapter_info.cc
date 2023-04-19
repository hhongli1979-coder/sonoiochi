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
void GeAdapterInfo::GetAttrAndValue() { info_.attr_value = adapter_->GetOpAttrList(); }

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
  auto &inputs = op_desc->GetIrInputs();
  for (const auto &[k, v] : adapter_->getInputMap()) {
    bool found = false;
    for (size_t ge_idx = 0; ge_idx < inputs.size(); ge_idx++) {
      if (inputs[ge_idx].first == v.name) {
        if (inputs[ge_idx].second == ::ge::kIrInputDynamic) {
          info_.input_mapping_flags |= GeTensorInfo::kDynamicInput;
        } else if (inputs[ge_idx].second == ::ge::kIrInputOptional) {
          info_.input_mapping_flags |= GeTensorInfo::kOptionalInput;
        }
        // for anf cnode, the 1st input is primitive name, so the real input index is `k - 1`
        int ms_idx = k - 1;
        // input: MindSpore Index --> GE(GraphEngine) Index
        info_.input_idx_ms2ge[ms_idx] = {ge_idx, inputs[ge_idx].second};
        if (ms_idx != static_cast<int>(ge_idx)) {
          info_.input_mapping_flags |= GeTensorInfo::kPermutedInput;
        }
        // input: GE(GraphEngine) Index --> MindSpore Index
        info_.input_idx_ge2ms[ge_idx] = ms_idx;
        found = true;
        break;
      }
    }
    if (!found) {
      MS_LOG(EXCEPTION) << " Can not find input param '" << v.name << "' in backend operator " << info_.op_type;
    }
  }
#ifdef DEBUG_ACL
  // TODO(fanrui): TO BE DELETED
  std::ostringstream oss;
  oss << "GE " << info_.op_type << "'s input map(MindSpore -> GE):";
  for (const auto &[k, v] : info_.input_idx_ms2ge) {
    oss << " [" << k << " -> " << v.first << "{" << v.second << "}]";
  }
  MS_LOG(WARNING) << oss.str();
#endif
}

void GeAdapterInfo::GetAclOutputIndicesMap(::ge::OpDesc::OpDescPtr op_desc) {
  auto &outputs = op_desc->GetIrOutputs();
  for (const auto &[k, v] : adapter_->getOutputMap()) {
    bool found = false;
    for (size_t ge_idx = 0; ge_idx < outputs.size(); ge_idx++) {
      if (outputs[ge_idx].first == v.name) {
        if (outputs[ge_idx].second == ::ge::kIrOutputDynamic) {
          info_.output_mapping_flags |= GeTensorInfo::kDynamicOutput;
        }
        int ms_idx = k;
        // output: MindSpore Index --> GE(GraphEngine) Index
        info_.output_idx_ms2ge[ms_idx] = {ge_idx, outputs[ge_idx].second};
        if (ms_idx != static_cast<int>(ge_idx)) {
          info_.output_mapping_flags |= GeTensorInfo::kPermutedOutput;
        }
        // output: GE(GraphEngine) Index --> MindSpore Index
        info_.output_idx_ge2ms[ge_idx] = ms_idx;
        found = true;
        break;
      }
    }
    if (!found) {
      MS_LOG(EXCEPTION) << " Can not find output param '" << v.name << "' in backend operator " << info_.op_type;
    }
  }
#ifdef DEBUG_ACL
  // TODO(fanrui): TO BE DELETED
  std::ostringstream oss;
  oss << "GE " << info_.op_type << "'s output map(MindSpore -> GE):";
  for (const auto &[k, v] : info_.output_idx_ms2ge) {
    oss << " [" << k << " -> " << v.first << "{" << v.second << "}]";
  }
  MS_LOG(WARNING) << oss.str();
#endif
}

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
    info_.input_attr_map.emplace(k, v.name);
  }
}

void GeAdapterInfo::GetAttrToInputMap() { info_.attr_input_map = std::move(adapter_->getAttrInputMap()); }

void GeAdapterInfo::InitInfo() {
  GetAttrAndValue();
  GetOpType();

  GetInputIdx();
  GetOutputIdx();

  GetInputSupportedDataType();
  GetOutputSupportedDataType();

  GetAttrMap();
  GetInputToAttrMap();
  GetAclInputsAndOutputs();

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
