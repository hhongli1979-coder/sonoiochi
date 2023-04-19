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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_GE_ADAPTER_INFO_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_GE_ADAPTER_INFO_H_

#include <map>
#include <string>
#include <memory>
#include <vector>
#include "ir/anf.h"
#include "ir/tensor.h"
#include "utils/hash_map.h"
#include "graph/op_desc.h"
#include "include/transform/graph_ir/types.h"
#include "transform/graph_ir/op_adapter_base.h"

namespace mindspore {
namespace transform {
using ShapeVector = std::vector<int64_t>;
using TensorPtr = mindspore::tensor::TensorPtr;

struct GeTensorInfo {
  enum InputMappingFlag {
    kDynamicInput = 1 << 0,   // has dynamic input
    kOptionalInput = 1 << 1,  // has optional input
    kPermutedInput = 1 << 2,  // input sequence changed
  };

  enum OutputMappingFlag {
    kDynamicOutput = 1 << 0,   // has dynamic output
    kPermutedOutput = 1 << 1,  // output sequence changed
  };

  std::string op_type;
  // TODO(zhongya): New attr
  std::map<std::string, ValuePtr> attr_value;

  // TODO(fanrui): New input/output
  mindspore::HashMap<std::string, std::string> attr_input_map;
  std::map<int, std::string> input_names;
  std::map<int, std::string> output_names;
  std::map<int, std::string> dyn_input_names;
  std::map<int, std::string> dyn_output_names;
  std::map<int, size_t> input_idx;
  std::map<int, size_t> output_idx;

  std::map<uint32_t, std::string> input_attr_map;
  std::map<std::string, std::string> attr_map;

  // map input/output indices of operator from MindSpore frontend to GraphEngine backend
  // K: MindSpore operator input index, V: GE operator input index and type info
  std::map<int, std::pair<size_t, enum ::ge::IrInputType>> input_idx_ms2ge;
  std::map<int, std::pair<size_t, enum ::ge::IrOutputType>> output_idx_ms2ge;

  // fields for recording the mapping flags of input/output
  unsigned int input_mapping_flags = 0;
  unsigned int output_mapping_flags = 0;

  // map input/output indices of operator from GraphEngine backend to MindSpore frontend
  // K: GE operator input index, V: MindSpore operator input index
  std::map<size_t, int> input_idx_ge2ms;
  std::map<size_t, int> output_idx_ge2ms;

  std::map<int, std::vector<enum ::ge::DataType>> input_supported_dtypes;
  std::map<int, std::vector<enum ::ge::DataType>> output_supported_dtypes;
};

class GeAdapterInfo {
 public:
  explicit GeAdapterInfo(const OpAdapterPtr &adpt) : adapter_(adpt) {}
  ~GeAdapterInfo() = default;

  void InitInfo();

  const std::string &op_type() const { return info_.op_type; }
  const std::map<std::string, ValuePtr> &attr_value() const { return info_.attr_value; }
  const std::map<int, size_t> &input_idx() const { return info_.input_idx; }
  const std::map<int, size_t> &output_idx() const { return info_.output_idx; }
  const std::map<uint32_t, std::string> &input_attr_map() const { return info_.input_attr_map; }
  const std::map<std::string, std::string> &attr_map() const { return info_.attr_map; }

  // Get number of inputs in mindspore operator prototype, not the real number of inputs
  size_t GetNumInputsOfMsOpProto() const {
    // Note: number of ms operator inputs(not real inputs) is equal to size of info_.input_idx_ms2ge
    return info_.input_idx_ms2ge.size();
  }

  const std::pair<size_t, enum ::ge::IrInputType> &GetGeInputByMsInputIndex(size_t ms_input_idx) const {
    auto iter = info_.input_idx_ms2ge.find(ms_input_idx);
    if (iter == info_.input_idx_ms2ge.end()) {
      MS_LOG(EXCEPTION) << "Find input info from GE operator " << info_.op_type << " for mindspore input index "
                        << ms_input_idx << " fail.";
    }
    return iter->second;
  }

  // Get number of outputs in mindspore operator prototype, not the real number of outputs
  size_t GetNumOutputsOfMsOpProto() const {
    // Note: number of ms operator outputs(not real outputs) is equal to size of info_.output_idx_ms2ge
    return info_.output_idx_ms2ge.size();
  }

  const std::pair<size_t, enum ::ge::IrOutputType> &GetGeOutputByMsOutputIndex(size_t ms_output_idx) const {
    auto iter = info_.output_idx_ms2ge.find(ms_output_idx);
    if (iter == info_.output_idx_ms2ge.end()) {
      MS_LOG(EXCEPTION) << "Find output info from GE operator " << info_.op_type << " for mindspore output index "
                        << ms_output_idx << " fail.";
    }
    return iter->second;
  }

  int GetMsInputByGeInputIndex(size_t ge_input_idx) const {
    auto iter = info_.input_idx_ge2ms.find(ge_input_idx);
    if (iter == info_.input_idx_ge2ms.end()) {
      MS_LOG(EXCEPTION) << "Find mindspore input info from GE operator " << info_.op_type << " for GE input index "
                        << ge_input_idx << " fail.";
    }
    return iter->second;
  }

  int GetMsOutputByGeOutputIndex(size_t ge_output_idx) const {
    auto iter = info_.output_idx_ge2ms.find(ge_output_idx);
    if (iter == info_.output_idx_ge2ms.end()) {
      MS_LOG(EXCEPTION) << "Find mindspore output info from GE operator " << info_.op_type << " for GE output index "
                        << ge_output_idx << " fail.";
    }
    return iter->second;
  }

  int GetInputMappingFlags() { return info_.input_mapping_flags; }

  int GetOutputMappingFlags() { return info_.output_mapping_flags; }

  const std::map<int, std::vector<enum ::ge::DataType>> &input_supported_dtypes() const {
    return info_.input_supported_dtypes;
  }
  const std::map<int, std::vector<enum ::ge::DataType>> &output_supported_dtypes() const {
    return info_.output_supported_dtypes;
  }
  const std::string GetAttrNameByMsInputIndex(const uint32_t &input_idx);
  const std::string GetAttrNameByMsAttrName(const std::string &ms_attr_name);
  void GetGeAttrValueByMsAttrValue(const std::string &attr_name, const ValuePtr &ms_value, ValuePtr &ge_value);
  void GetGeAttrValueByMsInputValue(const uint32_t &input_idx, const ValuePtr &ms_value, ValuePtr &ge_value);

 private:
  void GetAttrAndValue();
  void GetOpType();

  // TODO(fanrui): New input/output
  void GetAclInputsAndOutputs();
  void GetAclInputIndicesMap(::ge::OpDesc::OpDescPtr op_desc);
  void GetAclOutputIndicesMap(::ge::OpDesc::OpDescPtr op_desc);

  bool IsDynamicInput(size_t idx);
  void GetAclInputNames();
  void GetAclOutputNames();

  // attr
  void GetAttrMap();
  void GetInputToAttrMap();
  void GetAttrToInputMap();

  void GetAclDynamicInputNames();
  void GetAclDynamicOutputNames();
  void GetInputIdx();
  void GetOutputIdx();

  void GetInputSupportedDataType();
  void GetOutputSupportedDataType();

  OpAdapterPtr adapter_{nullptr};
  GeTensorInfo info_;
};

using GeAdapterInfoPtr = std::shared_ptr<GeAdapterInfo>;

class GeAdapterManager {
 public:
  static GeAdapterManager &GetInstance();
  GeAdapterInfoPtr GetInfo(const std::string &prim_name, bool is_training);

 private:
  GeAdapterManager() = default;
  ~GeAdapterManager() = default;
  mindspore::HashMap<std::string, GeAdapterInfoPtr> op_cache_;
};
}  // namespace transform
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_GE_ADAPTER_INFO_H_
