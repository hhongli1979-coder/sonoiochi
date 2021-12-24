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

#include "backend/kernel_compiler/tbe/tbe_json/single_tbe_json_creator.h"
#include <algorithm>
#include <string>
#include "frontend/parallel/ops_info/ops_utils.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/kernel_compiler/tbe/tbe_adapter.h"
#include "backend/kernel_compiler/tbe/tbe_convert_utils.h"
#include "backend/kernel_compiler/tbe/tbe_utils.h"
#include "runtime/dev.h"
#include "utils/ms_utils.h"
#include "utils/json_operation_utils.h"
#include "backend/kernel_compiler/tbe/tbe_json/tbe_json_utils.h"
#include "common/trans.h"

namespace mindspore::kernel {
using mindspore::kernel::tbe::TbeAdapter;
bool SingleTbeJsonCreator::GenJson(const AnfNodePtr &anf_node, nlohmann::json *kernel_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(kernel_json);
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  MS_LOG(DEBUG) << "Start, node [ " << op_name << " ].";
  nlohmann::json soc_info_json = kernel::tbe::TbeUtils::GenSocInfo();
  std::vector<nlohmann::json> op_list;
  if (!GenOpListJson(anf_node, &op_list)) {
    MS_LOG(ERROR) << "Anf Node [" << op_name << "] generate op_list json failed";
    return false;
  }
  (*kernel_json)[kJSocInfo] = soc_info_json;
  (*kernel_json)[kJOpList] = op_list;
  GenFusionOpName(kernel_json);
  AddOpNameForComputeNode(kernel_json);
  (*kernel_json)[kJFullName] = anf_node->fullname_with_scope();
  (*kernel_json)[kJGraphName] = "";
  (*kernel_json)[kJScopeID] = -1;
  (*kernel_json)[kJL1Size] = -1;
  MS_LOG(DEBUG) << "Json info name is : " << GetJsonName() << ", kernel json:" << kernel_json->dump();
  return true;
}

bool SingleTbeJsonCreator::GenOpListJson(const AnfNodePtr &anf_node, std::vector<nlohmann::json> *op_list_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_list_json);
  MS_LOG(DEBUG) << "Start.";
  nlohmann::json compute_json;
  if (!GenComputeJson(anf_node, &compute_json)) {
    MS_LOG(ERROR) << "Anf Node [" << AnfAlgo::GetCNodeName(anf_node) << "] generate compute json failed";
    return false;
  }
  GenDataJson(anf_node, compute_json, op_list_json);
  (*op_list_json).push_back(compute_json);
  MS_LOG(DEBUG) << "End.";
  return true;
}

void SingleTbeJsonCreator::GenDataJson(const AnfNodePtr &anf_node, const nlohmann::json &compute_json,
                                       std::vector<nlohmann::json> *op_list_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_list_json);
  MS_LOG(DEBUG) << "Start";
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, anf_node);
  auto inputs_ptr = op_info_ptr->inputs_ptr();
  auto inputs_json = GetJsonValue<std::vector<nlohmann::json>>(compute_json, kJInputDesc);
  for (size_t i = 0; i < inputs_ptr.size(); i++) {
    auto input_json = inputs_json.at(i);
    auto input_ptr = inputs_ptr[i];
    MS_EXCEPTION_IF_NULL(input_ptr);
    nlohmann::json data_json;
    std::vector<nlohmann::json> output_desc;
    if (input_json.is_array()) {
      data_json[kJName] = input_ptr->name() + "_dynamic";
      auto tmp_inputs = input_json.get<std::vector<nlohmann::json>>();
      std::copy(tmp_inputs.begin(), tmp_inputs.end(), std::back_inserter(output_desc));
    } else {
      data_json[kJName] = GetJsonValue<std::string>(input_json, kJName);
      output_desc.push_back(input_json);
    }
    data_json[kJOutputDesc] = output_desc;
    data_json[kJType] = kJData;
    (*op_list_json).push_back(data_json);
  }
  MS_LOG(DEBUG) << "End";
}

bool SingleTbeJsonCreator::GenInputsJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(compute_json);
  MS_LOG(DEBUG) << "Start.";
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);
  std::vector<OpIOInfoPtr> inputs_ptr = op_info_ptr->inputs_ptr();
  std::vector<nlohmann::json> inputs_json;
  if (inputs_ptr.empty()) {
    MS_LOG(DEBUG) << op_name << " registration info has no input info.";
    (*compute_json)[kJInputDesc] = inputs_json;
    return true;
  }
  std::vector<size_t> inputs_tensor_num;
  if (!TbeJsonUtils::GetInputsRealNum(anf_node, inputs_ptr, &inputs_tensor_num)) {
    return false;
  }

  std::vector<nlohmann::json> inputs_desc;
  size_t real_input_num = AnfAlgo::GetInputTensorNum(anf_node);
  for (size_t i = 0; i < real_input_num; i++) {
    nlohmann::json input_desc;
    GenInputDescJson(anf_node, i, &input_desc);
    inputs_desc.emplace_back(input_desc);
  }

  size_t need_input_num = std::accumulate(inputs_tensor_num.begin(), inputs_tensor_num.end(), static_cast<size_t>(0));
  // gen optional desc
  for (size_t i = AnfAlgo::GetInputTensorNum(anf_node); i < need_input_num; i++) {
    nlohmann::json input_desc;
    input_desc[kJValid] = false;
    input_desc[kJShape] = kJNull;
    input_desc[kJDataType] = 0;
    inputs_desc.emplace_back(input_desc);
  }

  std::vector<nlohmann::json> inputs_list;
  if (!AssignInputsJson(anf_node, inputs_desc, inputs_tensor_num, inputs_ptr, &inputs_list)) {
    return false;
  }

  TbeAdapter::InputOrderPass<nlohmann::json>(anf_node, inputs_list, &inputs_json);
  (*compute_json)[kJInputDesc] = inputs_json;
  MS_LOG(DEBUG) << "End.";
  return true;
}

void SingleTbeJsonCreator::GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index,
                                            nlohmann::json *input_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(input_desc);
  GenDesJsonCommon(input_desc);
  auto shape = TbeJsonUtils::GetInputDeviceShapeForTbeBuild(anf_node, real_input_index);
  auto ori_shape = TbeJsonUtils::GetInputOriShapeForTbeBuild(anf_node, real_input_index);
  if (shape.empty()) {
    shape.emplace_back(1);
  }
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }

  auto def_format = TbeJsonUtils::GetDefaultFormat(anf_node);
  auto format = AnfAlgo::GetInputFormat(anf_node, real_input_index);
  format = TbeAdapter::FormatPass(format, ori_shape.size());
  format =
    (def_format == kOpFormat_NCDHW && k3DFormatSet.find(format) == k3DFormatSet.end()) ? kOpFormat_NCDHW : format;
  (*input_desc)[kJDtype] = tbe::TypeIdToString(AnfAlgo::GetInputDeviceDataType(anf_node, real_input_index));
  (*input_desc)[kJDataType] = GetJsonValue<std::string>(*input_desc, kJDtype);
  (*input_desc)[kJOriShape] = ori_shape;
  (*input_desc)[kJOriFormat] = def_format;
  (*input_desc)[kJShape] = shape;
  (*input_desc)[kJFormat] = format;
  (*input_desc)[kJValid] = true;
  (*input_desc)[kJRange] = tbe::TbeDynamicShapeUtil::GetInputDynamicRange(anf_node, real_input_index, format);
  GenInputConstValue(anf_node, real_input_index, input_desc);
}

void GeneralizeTbeJsonCreator::GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index,
                                          nlohmann::json *input_desc) {
  SingleTbeJsonCreator::GenInputDescJson(anf_node, real_input_index, input_desc);
  auto shape = op_generalized_info_[real_input_index].shape;
  auto ori_shape = op_generalized_info_[real_input_index].ori_shape;
  (*input_desc)[kJRange] = op_generalized_info_[real_input_index].range;
  (*input_desc)[kJOriShape] = ori_shape;
  (*input_desc)[kJShape] = shape;                                        
}
void GeneralizeTbeJsonCreator::GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                                       nlohmann::json *output_desc) {
  SingleTbeJsonCreator::GenDescJson(anf_node, node_out_idx, desc_output_idx, output_desc);
  size_t real_input_num = AnfAlgo::GetInputTensorNum(anf_node);
  (*output_desc)[kJOriShape] = op_generalized_info_[real_input_num + node_out_idx].ori_shape;
  (*output_desc)[kJShape] = op_generalized_info_[real_input_num + node_out_idx].shape;
}

void GeneralizeTbeJsonCreator::GenOutputDescJson(const AnfNodePtr &anf_node, size_t node_out_idx,
                                             nlohmann::json *output_desc) {
  
  /*
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDescJson(anf_node, node_out_idx, node_out_idx, output_desc);
  output_desc->erase(kJOutputIndex);
  (*output_desc)[kJValid] = true;
  */
  SingleTbeJsonCreator::GenOutputDescJson(anf_node, node_out_idx, output_desc);
  size_t real_input_num = AnfAlgo::GetInputTensorNum(anf_node);
  (*output_desc)[kJRange] = op_generalized_info_[real_input_num + node_out_idx].range;
}

void GeneralizeTbeJsonCreator::GenOutputDataDescJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(compute_json);
  auto outputs_desc = GetJsonValue<std::vector<nlohmann::json>>(*compute_json, kJOutputDesc);
  std::vector<nlohmann::json> outputs_data_desc;
  for (auto output_desc : outputs_desc) {
    if (output_desc.find(kJOriShape) != output_desc.end()) {
      output_desc.erase(kJName);
      outputs_data_desc.push_back(output_desc);
    }
  }
  (*compute_json)[kJOutputDataDesc] = outputs_data_desc;
}

void SingleTbeJsonCreator::GenOutputDescJson(const AnfNodePtr &anf_node, size_t node_out_idx,
                                             nlohmann::json *output_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDescJson(anf_node, node_out_idx, node_out_idx, output_desc);
  output_desc->erase(kJOutputIndex);
  (*output_desc)[kJValid] = true;
  (*output_desc)[kJRange] =
    tbe::TbeDynamicShapeUtil::GetOutputDynamicRange(anf_node, node_out_idx, (*output_desc)[kJFormat]);
}

bool SingleTbeJsonCreator::AssignInputsJson(const AnfNodePtr &anf_node, const std::vector<nlohmann::json> &inputs_desc,
                                            const std::vector<size_t> &inputs_tensor_num,
                                            const std::vector<OpIOInfoPtr> &inputs_ptr,
                                            std::vector<nlohmann::json> *inputs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(inputs_json);
  MS_LOG(DEBUG) << "Start.";
  size_t inputs_desc_index = 0;
  for (size_t i = 0; i < inputs_tensor_num.size(); i++) {
    auto input_ptr = inputs_ptr[i];
    MS_EXCEPTION_IF_NULL(input_ptr);
    auto param_type = input_ptr->param_type();
    if (param_type == kJParamOptional) {
      nlohmann::json current_input_desc;
      // DynamicRnn and DynamicGRUV2 exist placeholder input
      current_input_desc = inputs_desc.at(inputs_desc_index);
      if (TbeAdapter::IsPlaceHolderInput(anf_node, input_ptr)) {
        current_input_desc[kJValid] = false;
      }
      current_input_desc[kJName] = input_ptr->name() + "_optional_";
      current_input_desc[kJParamType] = input_ptr->param_type();
      (*inputs_json).emplace_back(current_input_desc);
      inputs_desc_index++;
    } else if (param_type == kJParamDynamic) {
      std::vector<nlohmann::json> dynamic_inputs_desc;
      for (size_t j = 0; j < inputs_tensor_num[i]; j++) {
        auto current_input_desc = inputs_desc.at(inputs_desc_index);
        current_input_desc[kJName] = input_ptr->name() + "_dynamic_" + std::to_string(j);
        current_input_desc[kJParamType] = input_ptr->param_type();
        dynamic_inputs_desc.emplace_back(current_input_desc);
        inputs_desc_index++;
      }
      (*inputs_json).emplace_back(dynamic_inputs_desc);
    } else if (param_type == kJParamRequred) {
      auto current_input_desc = inputs_desc.at(inputs_desc_index);
      current_input_desc[kJName] = input_ptr->name() + "_0";
      current_input_desc[kJParamType] = input_ptr->param_type();
      (*inputs_json).emplace_back(current_input_desc);
      inputs_desc_index++;
    } else {
      MS_LOG(ERROR) << "Unsupported input param type:[" << param_type
                    << "], supported list: {optional, dynamic, required}.";
      return false;
    }
  }
  MS_LOG(DEBUG) << "End.";
  return true;
}

bool SingleTbeJsonCreator::GenOutputsJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(compute_json);
  MS_LOG(DEBUG) << "Start.";
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);
  std::vector<size_t> outputs_tensor_num;
  auto outputs_ptr = op_info_ptr->outputs_ptr();
  if (!TbeJsonUtils::GetOutputsRealNum(anf_node, outputs_ptr, &outputs_tensor_num)) {
    return false;
  }

  size_t sum_outputs_num =
    std::accumulate(outputs_tensor_num.begin(), outputs_tensor_num.end(), static_cast<size_t>(0));
  size_t real_output_num = AnfAlgo::GetOutputTensorNum(anf_node);
  std::vector<nlohmann::json> outputs_desc;
  for (size_t i = 0; i < real_output_num; i++) {
    nlohmann::json output_desc;
    GenOutputDescJson(anf_node, i, &output_desc);
    outputs_desc.emplace_back(output_desc);
  }

  for (size_t i = real_output_num; i < sum_outputs_num; i++) {
    nlohmann::json output_desc;
    output_desc[kJValid] = false;
    output_desc[kJShape] = kJNull;
    outputs_desc.emplace_back(output_desc);
  }

  std::vector<nlohmann::json> outputs_json;
  if (!AssignOutputsJson(anf_node, outputs_desc, outputs_tensor_num, outputs_ptr, &outputs_json)) {
    return false;
  }
  (*compute_json)[kJOutputDesc] = outputs_json;
  MS_LOG(DEBUG) << "End.";
  return true;
}

bool SingleTbeJsonCreator::AssignOutputsJson(const AnfNodePtr &anf_node,
                                             const std::vector<nlohmann::json> &outputs_desc,
                                             const std::vector<size_t> &outputs_tensor_num,
                                             const std::vector<OpIOInfoPtr> &outputs_ptr,
                                             std::vector<nlohmann::json> *outputs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_LOG(DEBUG) << "Start.";
  size_t outputs_desc_index = 0;
  for (size_t i = 0; i < outputs_tensor_num.size(); i++) {
    auto output_ptr = outputs_ptr[i];
    MS_EXCEPTION_IF_NULL(output_ptr);
    auto param_type = output_ptr->param_type();
    if (param_type == kJParamDynamic) {
      std::vector<nlohmann::json> dynamic_outputs_desc;
      for (size_t j = 0; j < outputs_tensor_num[i]; j++) {
        auto current_input_desc = outputs_desc.at(outputs_desc_index);
        current_input_desc[kJName] = output_ptr->name();
        current_input_desc[kJParamType] = output_ptr->param_type();
        dynamic_outputs_desc.emplace_back(current_input_desc);
        outputs_desc_index++;
      }
      (*outputs_json).emplace_back(dynamic_outputs_desc);
    } else if (param_type == kJParamRequred || param_type == kJParamOptional) {
      auto current_input_desc = outputs_desc.at(outputs_desc_index);
      current_input_desc[kJName] = output_ptr->name();
      current_input_desc[kJParamType] = output_ptr->param_type();
      (*outputs_json).emplace_back(current_input_desc);
      outputs_desc_index++;
    } else {
      MS_LOG(ERROR) << "Unsupported output param type:[" << param_type
                    << "], supported list: {required, dynamic, optional}.";
      return false;
    }
  }
  MS_LOG(DEBUG) << "End.";
  return true;
}

void SingleTbeJsonCreator::GenOtherJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(compute_json);
  MS_LOG(DEBUG) << "Start.";
  (*compute_json)[kJOriName] = {anf_node->fullname_with_scope()};
  (*compute_json)[kJBuildType] = kAccuratelyBuild;
  (*compute_json)[kJMissSupportInfo] = "";
  (*compute_json)[kJMaxKernelID] = kJMaxKernelIDValue;
  (*compute_json)[kJUnknowShape] = tbe::TbeDynamicShapeUtil::GetDynamicShapeAttr(anf_node);
  MS_LOG(DEBUG) << "End.";
}
void SelectTbeJsonCreator::GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                                       nlohmann::json *output_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesJsonCommon(output_desc);
  std::vector<int64_t> shape;
  std::vector<int64_t> ori_shape;
  ori_shape = TbeJsonUtils::GetOutputOriShapeForTbeBuild(anf_node, node_out_idx);
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }
  shape = ori_shape;

  auto def_format = TbeJsonUtils::GetDefaultFormat(anf_node);
  auto format = def_format;

  (*output_desc)[kJDataType] = tbe::TypeIdToString(AnfAlgo::GetOutputInferDataType(anf_node, node_out_idx));
  (*output_desc)[kJDtype] = GetJsonValue<std::string>(*output_desc, kJDataType);
  (*output_desc)[kJFormat] = format;
  (*output_desc)[kJOriFormat] = def_format;
  (*output_desc)[kJOriShape] = ori_shape;
  (*output_desc)[kJShape] = shape;
  (*output_desc)[kJOutputIndex] = desc_output_idx;
}

void SelectTbeJsonCreator::GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index,
                                            nlohmann::json *input_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesJsonCommon(input_desc);
  auto ori_shape = TbeJsonUtils::GetInputOriShapeForTbeBuild(anf_node, real_input_index);
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }
  auto shape = ori_shape;

  auto def_format = TbeJsonUtils::GetDefaultFormat(anf_node);
  auto format = def_format;
  (*input_desc)[kJDtype] = tbe::TypeIdToString(AnfAlgo::GetPrevNodeOutputInferDataType(anf_node, real_input_index));
  (*input_desc)[kJDataType] = GetJsonValue<std::string>(*input_desc, kJDtype);
  (*input_desc)[kJOriShape] = ori_shape;
  (*input_desc)[kJOriFormat] = def_format;
  (*input_desc)[kJShape] = shape;
  (*input_desc)[kJFormat] = format;
  (*input_desc)[kJValid] = true;
  (*input_desc)[kJRange] = tbe::TbeDynamicShapeUtil::GetInputDynamicRange(anf_node, real_input_index, format);
}

bool SelectTbeJsonCreator::AttrsJsonPostProcessing(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr,
                                                   nlohmann::json *attrs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);
  MS_EXCEPTION_IF_NULL(attrs_json);
  tbe::TbeAdapter::LayerNormAttrJsonPost(anf_node, attrs_json);
  return true;
}


void GeneralizeTbeJsonCreator::SetGeneralizedInfo(const OpGeneralizedInfo &info){
  op_generalized_info_ = info;
}
OpGeneralizedInfo GeneralizeTbeJsonCreator::GetGeneralizedInfo(){
  return op_generalized_info_; 
}
bool GeneralizeTbeJsonCreator::ConvertJsonStrToInfo(const std::string &json_str, OpGeneralizedInfo &info){
  nlohmann::json j = nlohmann::json::parse(json_str);
  if (j.is_array() && j.size() > 0){
    auto ge_result = j[0].find("result");
    if (ge_result != j[0].end() && ge_result.value() == "UNSUPPORTED"){
      return false; 
    }
  }
  while(j.is_array() && j.size() == 1){
    j = j[0];
  }
  for (nlohmann::json::iterator it = j.begin(); it != j.end(); ++it) {
    auto entry = *it;
    if(entry.is_object() && entry.find("shape") != entry.end()){
      GeneralizedInfo tmp; 
      auto format = entry["format"].get<std::string>();
      tmp.ori_shape = entry["ori_shape"].get<std::vector<int64_t>>();
      auto shape = entry["ori_shape"].get<std::vector<int64_t>>();
      auto range = entry["range"].get<RangePair>();
      if(entry.find("ori_range") != entry.end()){ 
        tmp.shape = shape.size() == tmp.ori_shape.size() ? tmp.ori_shape : trans::TransShapeToDevice(tmp.ori_shape, format); 
        tmp.ori_range = entry["ori_range"].get<RangePair>();
        tmp.range = tmp.ori_range.size() == range.size() ? tmp.ori_range : tbe::DynamicShapeRangeTrans(tmp.ori_range, format);
      }else{
        tmp.shape = shape;
        tmp.range = range;
      }
      info.push_back(tmp);
    }
  } 
  MS_LOG_WARNING << json_str;
  return true; 
}
void GeneralizeTbeJsonCreator::GenOtherJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  SingleTbeJsonCreator::GenOtherJson(anf_node, compute_json);
  (*compute_json)[kJUnknowShape] = true;
}

bool GeneralizeTbeJsonCreator::GeneralizeInfoWithDefaultRule(const AnfNodePtr &node){
  size_t real_input_num = AnfAlgo::GetInputTensorNum(node);
  std::string ori_format = TbeJsonUtils::IsNeedChangeDefaultFormat(node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
  for (size_t i = 0; i < real_input_num; i++) {
    auto ori_shape = TbeJsonUtils::GetInputOriShapeForTbeBuild(node, i);
    auto shape = TbeJsonUtils::GetInputDeviceShapeForTbeBuild(node, i);
    // TODO(hhf) : for test
    // for (const auto &shape_v : shape) {
    //   if (shape_v == -1) {
    //     return false;
    //   }
    // }
    auto format = AnfAlgo::GetInputFormat(node, i); // wrong format
    format = (ori_format == kOpFormat_NCDHW && k3DFormatSet.find(format) == k3DFormatSet.end()) ? kOpFormat_NCDHW : format; 
    ori_format = (format == kOpFormat_DEFAULT) ? kOpFormat_ND : ori_format; 
    auto ori_range = tbe::TbeDynamicShapeUtil::GetInputDynamicRange(node, i, ori_format);
    LimitedGeneralization(ori_shape, ori_format, ori_range, format);
  }
  
  size_t real_output_num = AnfAlgo::GetOutputTensorNum(node);
  for (size_t i = 0; i < real_output_num; i++) {
    nlohmann::json output_desc;
    auto ori_shape = TbeJsonUtils::GetOutputOriShapeForTbeBuild(node, i);
    auto format = AnfAlgo::GetOutputFormat(node, i); // wrong format
    format = (ori_format == kOpFormat_NCDHW && k3DFormatSet.find(format) == k3DFormatSet.end()) ? kOpFormat_NCDHW : format;
    ori_format = (format == kOpFormat_DEFAULT) ? kOpFormat_ND : ori_format; 
    auto ori_range = tbe::TbeDynamicShapeUtil::GetOutputDynamicRange(node, i, ori_format);
    LimitedGeneralization(ori_shape, ori_format, ori_range, format);
  }
  return true;
}
void GeneralizeTbeJsonCreator::LimitedGeneralization(const std::vector<int64_t> &ori_shape, const std::string &ori_format, const RangePair &ori_range, const std::string &format){
  RangePair new_ori_range;
  ShapeVector new_ori_shape;
  LimitedShapeGeneralization(ori_shape, ori_format, ori_range, new_ori_shape, new_ori_range);

  ShapeVector new_shape = trans::TransShapeToDevice(new_ori_shape, format); 
  RangePair new_range = tbe::DynamicShapeRangeTrans(new_ori_range, format);
  auto FixRange = [](RangePair &range){
    for(auto &r : range){
      if(r.first > r.second){
        r.second = -1;
      }
    }
  };
  FixRange(new_range);
  //LimitedShapeGeneralization(shape, format, range, new_shape, new_range);
  /*
  MS_LOG_WARNING << "ORI==============";
  MS_LOG_WARNING << "shape:" << new_ori_shape;
  std::ostringstream s;
  for(auto rangei : new_ori_range){
    s << "[" << rangei.first << ", "<< rangei.second << "]";
  }
  MS_LOG_WARNING << s.str();

  MS_LOG_WARNING << "DEVICE==============";
  MS_LOG_WARNING << "shape:" << new_shape;
  s.clear();
  for(auto rangei : new_range){
    s << "[" << rangei.first << ", "<< rangei.second << "]";
  }
  MS_LOG_WARNING << s.str();
  MS_LOG_WARNING << "==============";
  */
  //MS_LOG_WARNING << "generalzied ori_shape: "  <<  new_ori_shape << ":" << new_shape; 
  //MS_LOG_WARNING << "generalized ori_range: "  << new_ori_range << ":" << new_range;
  GeneralizedInfo info = {new_ori_shape, new_ori_range, new_shape, new_range};
  op_generalized_info_.push_back(info);
}

void GeneralizeTbeJsonCreator::Generalization(const std::vector<int64_t> &ori_shape, const std::string &ori_format, const RangePair &ori_range, const std::vector<int64_t> &shape, const std::string &format, const RangePair &range){
  RangePair new_ori_range;
  ShapeVector new_ori_shape;
  ShapeGeneralization(ori_shape, ori_format, ori_range, new_ori_shape, new_ori_range);
  RangePair new_range;
  ShapeVector new_shape;
  ShapeGeneralization(shape, format, range, new_shape, new_range);
  GeneralizedInfo info = {new_ori_shape, new_ori_range, new_shape, new_range};
  op_generalized_info_.push_back(info);
}

void GeneralizeTbeJsonCreator::ShapeLimitedGeneralize(const int64_t &shape_value, const int64_t &value_max, const RangePair &range_section, std::vector<int64_t> &new_shape, RangePair &new_shape_range ){
  if (shape_value == 0 || shape_value == 1 || range_section.empty()) {
      new_shape_range.emplace_back(std::pair<int64_t, int64_t>(shape_value, shape_value));
      new_shape.emplace_back(shape_value);
      return;
  }
  if (shape_value >= value_max) {
      new_shape_range.emplace_back(range_section.back());
      new_shape.emplace_back(-1);
  } else {
      auto item = std::find_if(range_section.begin(), range_section.end(),
                                [&](std::pair<int64_t, int64_t> range) -> bool {
                                    return (shape_value >= range.first && shape_value <= range.second);
                              });
      if (item != range_section.end()) {
          new_shape_range.emplace_back(*item);
          new_shape.emplace_back(-1);
      } else {
          MS_LOG_WARNING << "Not find range for " << shape_value <<" in range_section.";
          new_shape_range.emplace_back(std::pair<int64_t, int64_t>(shape_value, shape_value));
          new_shape.emplace_back(shape_value);
          return;
      }
  }
}

void GeneralizeTbeJsonCreator::LimitedShapeGeneralization(const std::vector<int64_t> &ori_shape, const std::string &ori_format, const RangePair &ori_range, std::vector<int64_t> &new_shape, RangePair &new_range){
  const RangePair DIM_N = {
  std::make_pair(1, 1), std::make_pair(2, 3), std::make_pair(4, 7),
  std::make_pair(8, 15), std::make_pair(16, 31), std::make_pair(32, -1)
  };
  const int64_t DIM_N_MAX = 32;

  const RangePair DIM_DHW = {
    std::make_pair(1, 3), std::make_pair(4, 15), std::make_pair(16, 31),
    std::make_pair(32, 63), std::make_pair(64, 127), std::make_pair(128, 191),
    std::make_pair(192, 255), std::make_pair(256, 511), std::make_pair(512, 767),
    std::make_pair(768, 1023), std::make_pair(1024, -1)
  };
  const int64_t DIM_DHW_MAX = 1024;
  if (ori_format == kOpFormat_ND || (ori_format == kOpFormat_NCHW && ori_shape.size() != ori_format.size())){
    for(size_t idx = 0; idx < ori_shape.size(); ++idx){
      ShapeLimitedGeneralize(ori_shape[idx], DIM_DHW_MAX, DIM_DHW, new_shape, new_range);
    }
  } else {
    if (ori_shape.size() != ori_format.size()){
      new_range = ori_range;
      new_shape = ori_shape; 
      return;
    }
    for(size_t idx = 0; idx < ori_shape.size(); ++idx){
      if (ori_format[idx] == 'C') {
        new_range.emplace_back(std::make_pair(ori_shape[idx], ori_shape[idx]));
        new_shape.emplace_back(ori_shape[idx]);
        continue;
      } else if (ori_format[idx] == 'N'){
        ShapeLimitedGeneralize(ori_shape[idx], DIM_N_MAX, DIM_N, new_shape, new_range);
      } else{
        ShapeLimitedGeneralize(ori_shape[idx], DIM_DHW_MAX, DIM_DHW, new_shape, new_range);
      }
    }
  }
}
void GeneralizeTbeJsonCreator::ShapeGeneralization(const std::vector<int64_t> &ori_shape, const std::string &ori_format, const RangePair &ori_range, std::vector<int64_t> &new_shape, RangePair &new_range){
  const std::map<std::string, int64_t> no_need_generalize_dims = {
    {"FRACTAL_NZ",        2},
    {"FRACTAL_Z",         2},
    {"FRACTAL_ZN_LSTM",   2},
    {"FRACTAL_Z_3D",      2},
    {"NC1HWC0",           1},
    {"C1HWNCoC0",         2},
    {"NDC1HWC0",          1}
  };
  std::vector<int64_t> scalar_shape = {1};
  if (ori_shape.empty() || ori_shape == scalar_shape) {
    new_shape = ori_shape; 
    new_range = ori_range;
  }
  int64_t exclude_dim = 0;
  auto iter = no_need_generalize_dims.find(ori_format);
  if (iter != no_need_generalize_dims.end()){
    exclude_dim = iter->second;
  }
  for (size_t i = 0; i < ori_shape.size(); i++) {
    if ((i + exclude_dim >= ori_shape.size() || ori_shape[i] == 0 || ori_shape[i] == 1)) {
      new_shape.push_back(ori_shape[i]);
      if (i < ori_range.size()) {
        new_range.push_back(ori_range[i]);
      }
    } else {
      new_shape.push_back(-1);
      new_range.push_back(std::pair<int64_t, int64_t>(1, -1));
    }
  }
}
}  // namespace mindspore::kernel
