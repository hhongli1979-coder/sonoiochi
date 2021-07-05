/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_TBE_JSON_CREATOR_H_
#define MINDSPORE_TBE_JSON_CREATOR_H_
#include <string>
#include <unordered_map>
#include <memory>
#include <map>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include "ir/dtype.h"
#include "backend/kernel_compiler/kernel.h"
#include "backend/kernel_compiler/kernel_fusion.h"
#include "backend/kernel_compiler/oplib/oplib.h"
#include "backend/kernel_compiler/tbe/tbe_adapter.h"

namespace mindspore::kernel {
enum class TypeID {
  kIntID = 0,
  kInt64ID,
  kStrID,
  kBoolID,
  kFloatID,
  kListIntID,
  kListFloatID,
  kListUInt64ID,
  kListListIntID
};
using ANodeFusionDataTypeMap = std::map<const AnfNodePtr, tbe::FusionDataType>;

class TbeJsonCreator {
 public:
  TbeJsonCreator() = default;
  ~TbeJsonCreator() = default;
  virtual bool GenJson(const AnfNodePtr &anf_node, nlohmann::json *kernel_json) { return false; }
  virtual bool GenJson(const FusionScopeInfo &fusion_scope_info, nlohmann::json *fusion_json) { return false; }
  virtual std::string GetJsonName() = 0;

 protected:
  bool GenAttrsJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr, nlohmann::json *attrs_json);
  virtual void FilterAttrs(const AnfNodePtr &anf_node, std::vector<OpAttrPtr> *attrs_ptr) {}
  void GenComputeCommonJson(const AnfNodePtr &anf_node, nlohmann::json *compute_op_json);
  virtual void GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                           nlohmann::json *output_desc);
  void GenDesCommonJson(nlohmann::json *output_desc);
  size_t GenJsonHash(nlohmann::json tbe_json);
  void DeleteDescName(nlohmann::json *desc_json);
  void AddOpNameForComputeNode(nlohmann::json *kernel_json);
  void GenFusionOpName(nlohmann::json *kernel_json, std::string &json_name);
};

class SingleTbeJsonCreator : public TbeJsonCreator {
 public:
  bool GenJson(const AnfNodePtr &anf_node, nlohmann::json *kernel_json) override;
  std::string GetJsonName() override { return json_name_; }

 protected:
  bool GenOpListJson(const AnfNodePtr &anf_node, std::vector<nlohmann::json> *op_list_json);
  bool GenComputeJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json);
  void GenDataJson(const AnfNodePtr &anf_node, const nlohmann::json &compute_json,
                   std::vector<nlohmann::json> *op_list_json);
  bool GenInputsJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr,
                     std::vector<nlohmann::json> *inputs_json);
  virtual void GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index, nlohmann::json *input_desc);
  bool AssignInputsJson(const AnfNodePtr &anf_node, const std::vector<nlohmann::json> &inputs_desc,
                        const std::vector<size_t> &inputs_tensor_num, const std::vector<OpIOInfoPtr> &inputs_ptr,
                        std::vector<nlohmann::json> *inputs_json);
  void GenOutputDescJson(const AnfNodePtr &input_node, size_t node_out_idx, nlohmann::json *input_desc);
  bool GenOutputsJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr,
                      std::vector<nlohmann::json> *outputs_json);
  bool AssignOutputsJson(const AnfNodePtr &anf_node, const std::vector<nlohmann::json> &outputs_desc,
                         const std::vector<size_t> &outputs_tensor_num, const std::vector<OpIOInfoPtr> &outputs_ptr,
                         std::vector<nlohmann::json> *outputs_json);
  void GenOtherJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr, nlohmann::json *compute_json);

 private:
  std::string json_name_;
};

class CheckTbeJsonCreator : public SingleTbeJsonCreator {
 protected:
  void GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                   nlohmann::json *output_desc) override;
  void GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index, nlohmann::json *input_desc) override;
};

class SelectTbeJsonCreator : public SingleTbeJsonCreator {
 protected:
  void FilterAttrs(const AnfNodePtr &anf_node, std::vector<OpAttrPtr> *attrs_ptr) override;
  void GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                   nlohmann::json *output_desc) override;
  void GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index, nlohmann::json *input_desc) override;
};

class BuildTbeJsonCreator : public SingleTbeJsonCreator {};

class FusionBuildTbeJsonCreator : public TbeJsonCreator {
 public:
  bool GenJson(const FusionScopeInfo &fusion_scope_info, nlohmann::json *fusion_json) override;
  std::string GetJsonName() override { return json_name_; }

 protected:
  bool GenOpList(const FusionScopeInfo &fusion_scope_info, std::vector<nlohmann::json> *fusion_json);
  bool GenComputeJson(const mindspore::AnfNodePtr &compute_node, nlohmann::json *compute_op_str, size_t *index);
  bool GenComputeInputJson(const mindspore::CNodePtr &cnode, std::vector<nlohmann::json> *input_desc_list,
                           size_t *index);
  bool CheckDynamicInput(const CNodePtr &cnode);
  bool GenComputeOutputJson(const mindspore::CNodePtr &cnode, std::vector<nlohmann::json> *output_desc_list,
                            std::vector<nlohmann::json> *output_data_desc_list);
  std::vector<size_t> GetDescOutputIndex(const std::vector<int64_t> &output_used_nums);
  void GenOutputDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                         nlohmann::json *output_desc, nlohmann::json *output_data_desc);
  void GenReusedOutputDesc(const AnfNodePtr &anf_node, size_t index, size_t output_index, nlohmann::json *output_desc,
                           size_t out_size);
  void GenOtherJson(const mindspore::CNodePtr &cnode, nlohmann::json *compute_op_str);
  bool GenDataJson(const std::vector<AnfNodePtr> &compute_nodes, const std::vector<nlohmann::json> &compute_json,
                   std::vector<nlohmann::json> *op_list_json, const ANodeFusionDataTypeMap &spec_data_input);
  bool CheckInput(const FusionScopeInfo &fusion_scope_info);

 private:
  std::string json_name_;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_TBE_JSON_CREATOR_H_
