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

#include "backend/kernel_compiler/tbe/tbe_json_creator.h"
#include <memory>
#include <map>
#include <list>
#include <algorithm>
#include "base/core_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/kernel_compiler/common_utils.h"
#include "backend/kernel_compiler/tbe/tbe_adapter.h"
#include "backend/kernel_compiler/tbe/tbe_convert_utils.h"
#include "backend/kernel_compiler/tbe/tbe_dynaminc_shape_util.h"
#include "backend/kernel_compiler/tbe/tbe_utils.h"
#include "utils/ms_context.h"
#include "runtime/dev.h"
#include "utils/trace_base.h"
#include "utils/ms_utils.h"
#include "utils/json_operation_utils.h"

namespace mindspore::kernel {
using mindspore::kernel::tbe::TbeAdapter;
constexpr auto kFusionOpList = "op_list";
constexpr auto kFusionKernelNamePrefix = "te_fusion_";
constexpr auto kOptional = "optional_";
constexpr auto kOpFormat_FRACTAL_Z = "FRACTAL_Z";
constexpr auto kPlatform = "platform";
constexpr auto kPlatTBE = "TBE";
constexpr auto kGenModel = "gen_model";
constexpr auto kSingle = "single";
constexpr auto kImplPath = "impl_path";
constexpr auto kJInputs = "inputs";
constexpr auto kJOutputs = "outputs";
constexpr auto kJAttrs = "attrs";
constexpr auto kJKernelName = "kernel_name";
constexpr auto kJFullName = "full_name";
constexpr auto kJOpInfo = "op_info";
constexpr auto kJDtype = "dtype";
constexpr auto kJName = "name";
constexpr auto kJOriShape = "ori_shape";
constexpr auto kJOriFormat = "ori_format";
constexpr auto kJShape = "shape";
constexpr auto kJFormat = "format";
constexpr auto kJValid = "valid";
constexpr auto kJParamType = "param_type";
constexpr auto kParamDynamic = "dynamic";
constexpr auto kParamRequred = "required";
constexpr auto kParamOptional = "optional";
constexpr auto kJDataType = "data_type";
constexpr auto kJOutputIndex = "output_index";
constexpr auto kJOutputDataDesc = "output_data_desc";
constexpr auto kJOutputDesc = "output_desc";
constexpr auto kJInputDesc = "input_desc";
constexpr auto kJRange = "range";
constexpr auto kVTypeInt = "int";
constexpr auto kVTypeStr = "str";
constexpr auto kVTypeBool = "bool";
constexpr auto kVTypeFloat = "float";
constexpr auto kVTypeListInt = "listInt";
constexpr auto kVTypeInt32 = "Int32";
constexpr auto kVTypeInt64 = "Int64";
constexpr auto kVTypeListUInt64 = "listUInt64";
constexpr auto kVTypeListFloat = "listFloat";
constexpr auto kVTypeListListInt = "listListInt";
constexpr auto kJValue = "value";
constexpr auto kJDynIndex = "dyn_index";
constexpr auto kJFuncName = "func_name";
constexpr auto kJL1AddrOffset = "L1_addr_offset";
constexpr auto kJL1FusionType = "L1_fusion_type";
constexpr auto kJL1WorkspaceSize = "L1_workspace_size";
constexpr auto kJAddrType = "addr_type";
constexpr auto kJSliceOffset = "slice_offset";
constexpr auto kJSplitIndex = "split_index";
constexpr auto kJTotalShape = "total_shape";
constexpr auto kJDynamicCompileStatic = "dynamic_compile_static";
constexpr auto kJInt64Mode = "int64mode";
constexpr auto kJValidShape = "valid_shape";
constexpr auto kJModuleName = "module_name";
constexpr auto kJModuleNamePrefix = "impl.";
constexpr auto kJModuleNameDynamicPrefix = "impl.dynamic.";
constexpr auto kJPattern = "pattern";
constexpr auto kJPyModulePath = "py_module_path";
constexpr auto kJAttrDesc = "attr_desc";
constexpr auto kJSocVersion = "socVersion";
constexpr auto kAutoTilingMode = "autoTilingMode";
constexpr auto kSOC_VERSION = "SOC_VERSION";
constexpr auto kJIsDynamicShape = "is_dynamic_shape";
constexpr auto kJDynamicIndex = "dynamic_index";
constexpr auto kJSocInfo = "SocInfo";
constexpr auto kJCoreNum = "coreNum";
constexpr auto kJCoreType = "coreType";
constexpr auto kJL1Fusion = "l1Fusion";
constexpr auto kJL2Fusion = "l2Fusion";
constexpr auto kJL2Mode = "l2Mode";
constexpr auto kJOpDebugLevel = "op_debug_level";
constexpr auto kJOpImplMode = "op_impl_mode";
constexpr auto kJOpImplModeList = "op_impl_mode_list";
constexpr auto kJFusionOpName = "fusion_op_name";
constexpr auto kJFusionOp = "fusion_op";
constexpr auto kJGraphID = "graph_id";
constexpr auto kJType = "type";
constexpr auto kJIsRef = "isRef";
constexpr auto kJDeviceId = "deviceId";
constexpr auto kJVectorFPCeiling = "vector_fp_ceiling";
constexpr auto kJL1Size = "l1_size";
constexpr auto kJScopeID = "scope_id";
constexpr auto kJGraphName = "graph_name";
constexpr auto kJOpList = "op_list";
constexpr auto kJNull = "NULL";
constexpr auto kJData = "Data";
constexpr auto kJOriName = "ori_name";
constexpr auto kJOpCompilerCacheMode = "op_compiler_cache_mode";
constexpr auto kJOpCompilerCacheDir = "op_compiler_cache_dir";
constexpr auto kJOpDebugDir = "op_debug_dir";
constexpr auto kJOpBankPath = "op_bank_path";
constexpr auto kJBuildType = "build_type";
constexpr auto kJMissSupportInfo = "miss_support_info";
constexpr auto kJMaxKernelID = "max_kernel_id";
constexpr auto kJOpName = "op_name";
constexpr auto kJUnknowShape = "unknown_shape";
constexpr auto kJListArgs = "list_args";

constexpr auto kAccuratelyBuild = "accurately_build";
constexpr auto kPyPath = "/usr/local/Ascend/opp/op_impl/built-in/ai_core/tbe";
constexpr auto kOpCompilerCachePath = "./cache_dir";
constexpr auto kOpDebugPath = "./debug_dir";
constexpr auto kOpBankPath = "./op_bank_path";

namespace {
std::unordered_map<std::string, TypeID> type_id_map = {{kVTypeInt, TypeID::kIntID},
                                                       {kVTypeInt64, TypeID::kInt64ID},
                                                       {kVTypeStr, TypeID::kStrID},
                                                       {kVTypeBool, TypeID::kBoolID},
                                                       {kVTypeFloat, TypeID::kFloatID},
                                                       {kVTypeListInt, TypeID::kListIntID},
                                                       {kVTypeListFloat, TypeID::kListFloatID},
                                                       {kVTypeListUInt64, TypeID::kListUInt64ID},
                                                       {kVTypeListListInt, TypeID::kListListIntID}};

bool GetInputsRealNum(const AnfNodePtr &anf_node, const std::vector<OpIOInfoPtr> &inputs_ptr,
                      std::vector<size_t> *inputs_num) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(inputs_num);
  auto primitive = AnfAlgo::GetCNodePrimitive(anf_node);
  // for dynamic input number, dyn_input_sizes has the info of dynamic input num for each input.
  auto dyn_input_sizes_ptr = primitive->GetAttr(kAttrDynInputSizes);
  std::vector<int64_t> dyn_input_sizes = (dyn_input_sizes_ptr != nullptr)
                                           ? GetValue<const std::vector<int64_t>>(dyn_input_sizes_ptr)
                                           : std::vector<int64_t>{};
  size_t dyn_input_index = 0;
  for (const auto &input_ptr : inputs_ptr) {
    if (input_ptr->param_type() == kParamDynamic) {
      if (dyn_input_index >= dyn_input_sizes.size()) {
        MS_LOG(ERROR) << "Dyn input index" << dyn_input_index << "is over dyn input num" << dyn_input_sizes.size();
        return false;
      } else {
        (*inputs_num).emplace_back(LongToSize(dyn_input_sizes[dyn_input_index]));
        dyn_input_index++;
      }
    } else {
      (*inputs_num).emplace_back(1);
    }
  }
  return true;
}

bool GetOutputsRealNum(const AnfNodePtr &anf_node, const std::vector<OpIOInfoPtr> &outputs_ptr,
                       std::vector<size_t> *outputs_num) {
  MS_EXCEPTION_IF_NULL(anf_node);
  size_t real_output_num = AnfAlgo::GetOutputTensorNum(anf_node);
  for (const auto &output_ptr : outputs_ptr) {
    if (output_ptr->param_type() == kParamDynamic) {
      if (outputs_ptr.size() > 1) {
        MS_LOG(ERROR) << "Dynamic output is unsupported multi output, node [ " << AnfAlgo::GetCNodeName(anf_node)
                      << " ] has " << outputs_ptr.size() << "outputs, however one of the outputs param_type is "
                      << output_ptr->param_type();
        return false;
      }
      outputs_num->emplace_back(real_output_num);
    } else {
      outputs_num->emplace_back(1);
    }
  }
  return true;
}

bool IsNeedChangeDefaultFormat(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  return anf_node->isa<CNode>() && AnfAlgo::HasNodeAttr(kAttrFormat, anf_node->cast<CNodePtr>()) &&
         AnfAlgo::GetNodeAttr<std::string>(anf_node, kAttrFormat) == kOpFormat_NCDHW;
}

bool ParseListIntValue(const mindspore::ValuePtr &value, std::vector<int64_t> *attr_value) {
  auto value_type = value->type();
  if (value_type == nullptr) {
    MS_LOG(ERROR) << "Value's type is null.";
    return false;
  }
  if (value_type->ToString() == kVTypeInt64) {
    attr_value->push_back(GetValue<int64_t>(value));
  } else {
    auto vec = value->isa<ValueTuple>() ? value->cast<ValueTuplePtr>()->value() : value->cast<ValueListPtr>()->value();
    if (!vec.empty()) {
      if (vec[0]->isa<Int32Imm>()) {
        std::vector<int32_t> attr_value_me = GetValue<std::vector<int32_t>>(value);
        (void)std::transform(attr_value_me.begin(), attr_value_me.end(), std::back_inserter(*attr_value),
                             [](const int &value) { return static_cast<int64_t>(value); });
      } else {
        *attr_value = GetValue<std::vector<int64_t>>(value);
      }
    }
  }
  return true;
}

bool ParseAttrValue(const std::string &type, const mindspore::ValuePtr &value, nlohmann::json *attr_obj) {
  MS_EXCEPTION_IF_NULL(attr_obj);
  if (value == nullptr) {
    MS_LOG(ERROR) << "Node's attr value is null.";
    return false;
  }
  auto result = type_id_map.find(type);
  if (result == type_id_map.end()) {
    MS_LOG(ERROR) << "Type: " << type << "not support";
    return false;
  }
  switch (result->second) {
    case TypeID::kIntID:
      (*attr_obj)[kJValue] = value->isa<Int32Imm>() ? GetValue<int>(value) : GetValue<int64_t>(value);
      break;
    case TypeID::kInt64ID:
      (*attr_obj)[kJValue] = GetValue<int64_t>(value);
      break;
    case TypeID::kStrID: {
      auto attr_value = GetValue<std::string>(value);
      (*attr_obj)[kJValue] = attr_value == kOpFormat_FRAC_Z ? kOpFormat_FRACTAL_Z : attr_value;
      break;
    }
    case TypeID::kBoolID:
      (*attr_obj)[kJValue] = GetValue<bool>(value);
      break;
    case TypeID::kFloatID:
      (*attr_obj)[kJValue] = GetValue<float>(value);
      break;
    case TypeID::kListIntID: {
      std::vector<int64_t> attr_value;
      if (!ParseListIntValue(value, &attr_value)) {
        MS_LOG(ERROR) << "Parse list_value failed, maybe the input is a nullptr.";
        return false;
      }
      (*attr_obj)[kJValue] = attr_value;
      break;
    }
    case TypeID::kListFloatID: {
      auto value_type = value->type();
      if (value_type == nullptr) {
        MS_LOG(ERROR) << "Value's type is null.";
        return false;
      }
      (*attr_obj)[kJValue] = value_type->ToString() == kVTypeFloat ? std::vector<float>{GetValue<float>(value)}
                                                                   : GetValue<std::vector<float>>(value);
      break;
    }
    case TypeID::kListUInt64ID:
      (*attr_obj)[kJValue] = GetValue<std::vector<size_t>>(value);
      break;
    case TypeID::kListListIntID:
      (*attr_obj)[kJValue] = GetValue<std::vector<std::vector<int64_t>>>(value);
      break;
  }
  return true;
}

bool ParseAttrDefaultValue(const std::string &type, const std::string &value, nlohmann::json *attr_obj) {
  MS_EXCEPTION_IF_NULL(attr_obj);
  auto result = type_id_map.find(type);
  if (result == type_id_map.end()) {
    MS_LOG(ERROR) << "Type: " << type << "not support";
    return false;
  }
  switch (result->second) {
    case TypeID::kIntID:
      (*attr_obj)[kJValue] = std::stoi(value);
      break;
    case TypeID::kInt64ID:
      (*attr_obj)[kJValue] = std::stoll(value);
      break;
    case TypeID::kStrID:
      (*attr_obj)[kJValue] = value;
      break;
    case TypeID::kBoolID: {
      bool attr_value = false;
      std::istringstream(value) >> std::boolalpha >> attr_value;
      (*attr_obj)[kJValue] = attr_value;
      break;
    }
    case TypeID::kFloatID:
      (*attr_obj)[kJValue] = std::stof(value);
      break;
    case TypeID::kListIntID: {
      std::stringstream string_value(value);
      std::string list_elem;
      std::vector<int64_t> attrs_value;
      while (std::getline(string_value, list_elem, ',')) {
        attrs_value.push_back(std::stoi(list_elem));
      }
      (*attr_obj)[kJValue] = attrs_value;
      break;
    }
    default:
      MS_LOG(ERROR) << "Type: " << type << "not support";
      return false;
  }
  return true;
}
}  // namespace

void TbeJsonCreator::GenFusionOpName(nlohmann::json *kernel_json, std::string &json_name) {
  size_t hash_id = GenJsonHash((*kernel_json));
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto device_id = context_ptr->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  for (auto node_json : (*kernel_json)[kJOpList]) {
    if (GetJsonValue<std::string>(node_json, kJType) != kJData) {
      json_name.append(node_json[kJFuncName]);
      json_name.append("_");
    }
  }
  json_name = json_name + std::to_string(hash_id) + "_" + std::to_string(device_id);
  MS_LOG(INFO) << "Generate Json name: " << json_name;
  (*kernel_json)[kJFusionOpName] = json_name;
}

void TbeJsonCreator::DeleteDescName(nlohmann::json *desc_jsons) {
  for (auto &desc_json : (*desc_jsons)) {
    if (desc_json.is_array()) {
      for (auto &desc_item : desc_json) {
        desc_item.erase(kJName);
      }
    } else {
      desc_json.erase(kJName);
    }
  }
}

size_t TbeJsonCreator::GenJsonHash(nlohmann::json tbe_json) {
  auto &op_lists = tbe_json.at(kJOpList);
  for (auto &op : op_lists) {
    op.erase(kJName);
    op.erase(kJOriName);
    DeleteDescName(&op.at(kJOutputDesc));
    if (op[kJType] != kJData) {
      DeleteDescName(&op.at(kJInputDesc));
    }
  }
  return std::hash<std::string>()(tbe_json.dump());
}

void TbeJsonCreator::AddOpNameForComputeNode(nlohmann::json *kernel_json) {
  auto op_name = GetJsonValue<std::string>((*kernel_json), kJFusionOpName);
  for (auto &node_json : (*kernel_json).at(kJOpList)) {
    // compute node
    if (GetJsonValue<std::string>(node_json, kJType) != kJData) {
      node_json[kJOpName] = op_name;
    }
  }
}

bool TbeJsonCreator::GenAttrsJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info, nlohmann::json *attrs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_info);
  MS_EXCEPTION_IF_NULL(attrs_json);
  auto attrs_ptr = op_info->attrs_ptr();
  // TODO(xxx): Hard-coded TbeAdapter::RunAttrPass common pass
  if (TbeAdapter::RunAttrPass(anf_node, attrs_ptr, attrs_json)) {
    return true;
  }
  // special pass
  FilterAttrs(anf_node, &attrs_ptr);

  std::string op_name = AnfAlgo::GetCNodeName(anf_node);
  auto primitive = AnfAlgo::GetCNodePrimitive(anf_node);
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &attr_ptr : attrs_ptr) {
    std::string attr_name = attr_ptr->name();
    nlohmann::json attr_obj;
    attr_obj[kJName] = attr_name;
    if (primitive->GetAttr(attr_name) != nullptr) {
      if (!ParseAttrValue(attr_ptr->type(), primitive->GetAttr(attr_name), &attr_obj)) {
        MS_LOG(EXCEPTION) << "op [ " << op_info->op_name() << " ]'s attr [ " << attr_name << " ] generates failed";
      }
      attr_obj[kJValid] = true;
    } else {
      auto default_value = attr_ptr->default_value();
      if (!default_value.empty()) {
        if (!ParseAttrDefaultValue(attr_ptr->type(), default_value, &attr_obj)) {
          MS_LOG(EXCEPTION) << "op [ " << op_info->op_name() << " ]'s default attr [ " << attr_name
                            << " ] generates failed";
        }
        attr_obj[kJValid] = true;
      } else {
        MS_LOG(INFO) << "op " << op_name << "'s attr \"" << attr_name << "\" should have a default value.";
        if (!op_info->impl_path().empty() && attr_ptr->param_type() == kParamRequred) {
          MS_LOG(EXCEPTION) << "Op name: " << op_info->op_name() << " attr: " << attr_name
                            << " is required, but not set.";
        } else {
          attr_obj[kJValid] = false;
        }
      }
    }
    (*attrs_json).push_back(attr_obj);
  }
  return true;
}

void TbeJsonCreator::GenComputeCommonJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(compute_json);
  auto cnode = anf_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto op_name = AnfAlgo::GetCNodeName(cnode);
  auto op_info_ptr = tbe::TbeDynamicShapeUtil::FindOp(op_name, cnode);
  auto func_name = op_info_ptr->kernel_name();
  (*compute_json)[kJFuncName] = func_name;
  auto python_module_path = op_info_ptr->impl_path();
  if (python_module_path.empty()) {
    python_module_path = kPyPath;
  }
  (*compute_json)[kJPyModulePath] = python_module_path;
  (*compute_json)[kJDynamicCompileStatic] = false;
  (*compute_json)[kJInt64Mode] = false;
  (*compute_json)[kJName] = cnode->fullname_with_scope();
  (*compute_json)[kJPattern] = kernel::GetFusionNameByType(AnfAlgo::GetFusionType(cnode));
  (*compute_json)[kJModuleName] = kJModuleNamePrefix + func_name;

  nlohmann::json attrs_json;
  GenAttrsJson(cnode, op_info_ptr, &attrs_json);

  nlohmann::json attrs_desc;
  for (const auto &attr : attrs_json) {
    if (GetJsonValue<std::string>(attr, kJName) != kJIsRef && GetJsonValue<bool>(attr, kJValid)) {
      attrs_desc.push_back(attr.at(kJValue));
    }
  }
  if (!attrs_desc.empty()) {
    (*compute_json)[kJAttrDesc] = attrs_desc;
  }
}

// node_out_idx: node output index
// desc_output_idx: this index use to add json
void TbeJsonCreator::GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                                 nlohmann::json *output_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesCommonJson(output_desc);
  std::vector<int64_t> shape;
  std::vector<int64_t> ori_shape;
  AnfAlgo::GetRealDynamicShape(AnfAlgo::GetOutputDeviceShape(anf_node, node_out_idx), NOT_NULL(&shape));
  AnfAlgo::GetRealDynamicShape(AnfAlgo::GetOutputInferShape(anf_node, node_out_idx), NOT_NULL(&ori_shape));
  if (shape.empty()) {
    shape.emplace_back(1);
  }
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }

  auto full_name = anf_node->fullname_with_scope();
  auto output_desc_name = node_out_idx > 0 ? (full_name + "_" + std::to_string(node_out_idx)) : full_name;

  // !! Note: format: only data node's output use it
  auto format = AnfAlgo::GetOutputFormat(anf_node, node_out_idx);
  format = TbeAdapter::FormatPass(format, ori_shape.size());
  auto def_format = IsNeedChangeDefaultFormat(anf_node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
  format =
    (def_format == kOpFormat_NCDHW && k3DFormatSet.find(format) == k3DFormatSet.end()) ? kOpFormat_NCDHW : format;

  (*output_desc)[kJDataType] = tbe::TypeIdToString(AnfAlgo::GetOutputDeviceDataType(anf_node, node_out_idx));
  (*output_desc)[kJFormat] = format;
  (*output_desc)[kJOriFormat] = def_format;
  (*output_desc)[kJOriShape] = ori_shape;
  (*output_desc)[kJShape] = shape;
  (*output_desc)[kJName] = output_desc_name;
  // !! Note: output_index, only node's output use it
  (*output_desc)[kJOutputIndex] = desc_output_idx;
}

void TbeJsonCreator::GenDesCommonJson(nlohmann::json *output_desc) {
  MS_EXCEPTION_IF_NULL(output_desc);
  (*output_desc)[kJL1AddrOffset] = 0;
  (*output_desc)[kJL1FusionType] = -1;
  (*output_desc)[kJL1WorkspaceSize] = -1;
  (*output_desc)[kJAddrType] = 0;
  (*output_desc)[kJSliceOffset] = nlohmann::json::array();
  (*output_desc)[kJSplitIndex] = 0;
  (*output_desc)[kJTotalShape] = nlohmann::json::array();
  (*output_desc)[kJValidShape] = nlohmann::json::array();
}

bool SingleTbeJsonCreator::GenJson(const AnfNodePtr &anf_node, nlohmann::json *kernel_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(kernel_json);
  json_name_.clear();
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  auto full_name = anf_node->fullname_with_scope();
  MS_LOG(INFO) << "Start, node [ " << op_name << " ].";
  nlohmann::json soc_info_json;
  std::vector<nlohmann::json> op_list;
  kernel::tbe::TbeUtils::GenSocInfo(&soc_info_json);
  if (!GenOpListJson(anf_node, &op_list)) {
    MS_LOG(ERROR) << "Anf Node [" << op_name << "] generate op_list json failed";
    return false;
  }
  (*kernel_json)[kJSocInfo] = soc_info_json;
  (*kernel_json)[kJOpList] = op_list;

  GenFusionOpName(kernel_json, json_name_);
  AddOpNameForComputeNode(kernel_json);
  (*kernel_json)[kJL1Size] = -1;
  (*kernel_json)[kJFullName] = full_name;
  (*kernel_json)[kJGraphName] = "";
  (*kernel_json)[kJScopeID] = -1;
  // TODO(xxx): INFO->DEBUG
  MS_LOG(DEBUG) << "Json info name is : " << GetJsonName() << ", kernel json:" << kernel_json->dump();
  return true;
}

bool SingleTbeJsonCreator::GenOpListJson(const AnfNodePtr &anf_node, std::vector<nlohmann::json> *op_list_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_list_json);
  MS_LOG(INFO) << "Start.";
  nlohmann::json compute_json;
  if (!GenComputeJson(anf_node, &compute_json)) {
    MS_LOG(ERROR) << "Anf Node [" << AnfAlgo::GetCNodeName(anf_node) << "] generate compute json failed";
    return false;
  }
  GenDataJson(anf_node, compute_json, op_list_json);
  (*op_list_json).push_back(compute_json);
  MS_LOG(INFO) << "End.";
  return true;
}

bool SingleTbeJsonCreator::GenComputeJson(const AnfNodePtr &anf_node, nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(compute_json);
  MS_LOG(INFO) << "Start.";
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  auto op_info_ptr = mindspore::kernel::tbe::TbeDynamicShapeUtil::FindOp(op_name, anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);

  std::vector<nlohmann::json> inputs_json;
  if (!GenInputsJson(anf_node, op_info_ptr, &inputs_json)) {
    MS_LOG(ERROR) << "Anf Node [" << op_name << "] generate inputs json failed";
    return false;
  }
  std::vector<nlohmann::json> outputs_json;
  if (!GenOutputsJson(anf_node, op_info_ptr, &outputs_json)) {
    MS_LOG(ERROR) << "Anf Node [" << op_name << "] generate outputs json failed";
    return false;
  }
  auto op_desc = AnfAlgo::GetOutputDataDesc(anf_node);
  if (op_desc.empty()) {
    (*compute_json)[kJOutputDataDesc] = outputs_json;
  } else {
    (*compute_json)[kJOutputDataDesc] = GetJsonValue<nlohmann::json>(op_desc.at(0), kJListArgs);
  }
  (*compute_json)[kJInputDesc] = inputs_json;
  (*compute_json)[kJOutputDesc] = outputs_json;
  GenOtherJson(anf_node, op_info_ptr, compute_json);
  MS_LOG(INFO) << "End.";
  return true;
}

void SingleTbeJsonCreator::GenDataJson(const AnfNodePtr &anf_node, const nlohmann::json &compute_json,
                                       std::vector<nlohmann::json> *op_list_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_list_json);
  MS_LOG(INFO) << "Start";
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
  MS_LOG(INFO) << "End";
}

bool SingleTbeJsonCreator::GenInputsJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr,
                                         std::vector<nlohmann::json> *inputs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);
  MS_EXCEPTION_IF_NULL(inputs_json);
  MS_LOG(INFO) << "Start.";
  std::string op_name = AnfAlgo::GetCNodeName(anf_node);
  std::vector<OpIOInfoPtr> inputs_ptr = op_info_ptr->inputs_ptr();
  if (inputs_ptr.empty()) {
    MS_LOG(WARNING) << op_name << "registration info has no input info.";
    return true;
  }
  std::vector<size_t> inputs_tensor_num;
  if (!GetInputsRealNum(anf_node, inputs_ptr, &inputs_tensor_num)) {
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
  TbeAdapter::InputOrderPass<nlohmann::json>(op_name, inputs_list, inputs_json);
  MS_LOG(INFO) << "End.";
  return true;
}

void SingleTbeJsonCreator::GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index,
                                            nlohmann::json *input_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(input_desc);
  GenDesCommonJson(input_desc);
  auto shape = AnfAlgo::GetInputDeviceShape(anf_node, real_input_index);
  auto ori_shape = AnfAlgo::GetPrevNodeOutputInferShape(anf_node, real_input_index);
  if (shape.empty()) {
    shape.emplace_back(1);
  }
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }

  auto def_format = IsNeedChangeDefaultFormat(anf_node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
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
}

void SingleTbeJsonCreator::GenOutputDescJson(const AnfNodePtr &input_node, size_t node_out_idx,
                                             nlohmann::json *input_desc) {
  MS_EXCEPTION_IF_NULL(input_node);
  GenDescJson(input_node, node_out_idx, node_out_idx, input_desc);
  input_desc->erase(kJOutputIndex);
  (*input_desc)[kJDtype] = GetJsonValue<std::string>(*input_desc, kJDataType);
  (*input_desc)[kJValid] = true;
  (*input_desc)[kJRange] =
    tbe::TbeDynamicShapeUtil::GetOutputDynamicRange(input_node, node_out_idx, (*input_desc)[kJFormat]);
}

bool SingleTbeJsonCreator::AssignInputsJson(const AnfNodePtr &anf_node, const std::vector<nlohmann::json> &inputs_desc,
                                            const std::vector<size_t> &inputs_tensor_num,
                                            const std::vector<OpIOInfoPtr> &inputs_ptr,
                                            std::vector<nlohmann::json> *inputs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(inputs_json);
  MS_LOG(INFO) << "Start.";
  size_t inputs_desc_index = 0;
  for (size_t i = 0; i < inputs_tensor_num.size(); i++) {
    auto input_ptr = inputs_ptr[i];
    MS_EXCEPTION_IF_NULL(input_ptr);
    auto param_type = input_ptr->param_type();
    if (param_type == kParamOptional) {
      nlohmann::json current_input_desc;
      if (TbeAdapter::IsPlaceHolderInput(anf_node, input_ptr)) {
        current_input_desc[kJValid] = false;
        current_input_desc[kJShape] = kJNull;
        current_input_desc[kJDataType] = 0;
      } else {
        current_input_desc = inputs_desc.at(inputs_desc_index);
      }
      current_input_desc[kJName] = input_ptr->name() + "_optional_";
      current_input_desc[kJParamType] = input_ptr->param_type();
      (*inputs_json).emplace_back(current_input_desc);
      inputs_desc_index++;
    } else if (param_type == kParamDynamic) {
      std::vector<nlohmann::json> dynamic_inputs_desc;
      for (size_t j = 0; j < inputs_tensor_num[i]; j++) {
        auto current_input_desc = inputs_desc.at(inputs_desc_index);
        current_input_desc[kJName] = input_ptr->name() + "_dynamic_" + std::to_string(j);
        current_input_desc[kJParamType] = input_ptr->param_type();
        dynamic_inputs_desc.emplace_back(current_input_desc);
        inputs_desc_index++;
      }
      (*inputs_json).emplace_back(dynamic_inputs_desc);
    } else if (param_type == kParamRequred) {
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
  MS_LOG(INFO) << "End.";
  return true;
}

bool SingleTbeJsonCreator::GenOutputsJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr,
                                          std::vector<nlohmann::json> *outputs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);
  MS_EXCEPTION_IF_NULL(outputs_json);
  MS_LOG(INFO) << "Start.";
  std::vector<size_t> outputs_tensor_num;
  auto outputs_ptr = op_info_ptr->outputs_ptr();
  if (!GetOutputsRealNum(anf_node, outputs_ptr, &outputs_tensor_num)) {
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
  if (!AssignOutputsJson(anf_node, outputs_desc, outputs_tensor_num, outputs_ptr, outputs_json)) {
    return false;
  }
  MS_LOG(INFO) << "End.";
  return true;
}

bool SingleTbeJsonCreator::AssignOutputsJson(const AnfNodePtr &anf_node,
                                             const std::vector<nlohmann::json> &outputs_desc,
                                             const std::vector<size_t> &outputs_tensor_num,
                                             const std::vector<OpIOInfoPtr> &outputs_ptr,
                                             std::vector<nlohmann::json> *outputs_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_LOG(INFO) << "Start.";
  size_t outputs_desc_index = 0;
  for (size_t i = 0; i < outputs_tensor_num.size(); i++) {
    auto output_ptr = outputs_ptr[i];
    MS_EXCEPTION_IF_NULL(output_ptr);
    auto param_type = output_ptr->param_type();
    if (param_type == kParamDynamic) {
      std::vector<nlohmann::json> dynamic_outputs_desc;
      for (size_t j = 0; j < outputs_tensor_num[i]; j++) {
        auto current_input_desc = outputs_desc.at(outputs_desc_index);
        current_input_desc[kJName] = output_ptr->name();
        current_input_desc[kJParamType] = output_ptr->param_type();
        dynamic_outputs_desc.emplace_back(current_input_desc);
        outputs_desc_index++;
      }
      (*outputs_json).emplace_back(dynamic_outputs_desc);
    } else if (param_type == kParamRequred || param_type == kParamOptional) {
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
  MS_LOG(INFO) << "End.";
  return true;
}

void SingleTbeJsonCreator::GenOtherJson(const AnfNodePtr &anf_node, const OpInfoPtr &op_info_ptr,
                                        nlohmann::json *compute_json) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(op_info_ptr);
  MS_EXCEPTION_IF_NULL(compute_json);
  MS_LOG(INFO) << "Start.";
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  auto iter = tbe::opTypeAdapter.find(op_name);
  (*compute_json)[kJOriName] = {anf_node->fullname_with_scope()};
  (*compute_json)[kJType] = (iter != tbe::opTypeAdapter.end()) ? iter->second : op_name;
  (*compute_json)[kJBuildType] = kAccuratelyBuild;
  (*compute_json)[kJMissSupportInfo] = "";
  (*compute_json)[kJMaxKernelID] = 10;
  (*compute_json)[kJUnknowShape] = tbe::TbeDynamicShapeUtil::GetDynamicShapeAttr(anf_node);
  GenComputeCommonJson(anf_node, compute_json);
  MS_LOG(INFO) << "End.";
}

bool FusionBuildTbeJsonCreator::GenJson(const FusionScopeInfo &fusion_scope_info, nlohmann::json *fusion_json) {
  MS_EXCEPTION_IF_NULL(fusion_json);
  json_name_.clear();
  MS_LOG(INFO) << "Start Generate Fusion Json, Fusion Node: " << fusion_scope_info.full_name;
  nlohmann::json soc_info_json;
  kernel::tbe::TbeUtils::GenSocInfo(&soc_info_json);
  (*fusion_json)[kJSocInfo] = soc_info_json;

  std::vector<nlohmann::json> op_list_json;
  if (!GenOpList(fusion_scope_info, &op_list_json)) {
    MS_LOG(INFO) << "Generate fusion json failed.";
    return false;
  }
  (*fusion_json)[kJOpList] = op_list_json;

  json_name_ = kFusionKernelNamePrefix;
  GenFusionOpName(fusion_json, json_name_);
  AddOpNameForComputeNode(fusion_json);
  (*fusion_json)[kJL1Size] = -1;
  (*fusion_json)[kJGraphName] = "";
  (*fusion_json)[kJScopeID] = fusion_scope_info.scope_id;
  (*fusion_json)[kJFullName] = fusion_scope_info.full_name;
  // TODO(xxx): INFO->DEBUG
  MS_LOG(DEBUG) << "Json name is : " << json_name_ << ", fusion json:" << fusion_json->dump();
  return true;
}

bool FusionBuildTbeJsonCreator::GenOpList(const FusionScopeInfo &fusion_scope_info,
                                          std::vector<nlohmann::json> *fusion_json) {
  MS_EXCEPTION_IF_NULL(fusion_json);
  MS_LOG(INFO) << "Start";
  if (!CheckInput(fusion_scope_info)) {
    return false;
  }
  ANodeFusionDataTypeMap spec_data_input;
  if (!TbeAdapter::GetSpecDataInput(fusion_scope_info, &spec_data_input)) {
    return false;
  }

  size_t index = 0;
  auto compute_nodes = fusion_scope_info.compute_nodes;
  std::vector<nlohmann::json> compute_list;
  for (const auto &compute_node : compute_nodes) {
    nlohmann::json compute_json;
    if (!GenComputeJson(compute_node, &compute_json, &index)) {
      MS_LOG(INFO) << "Fusion Error: gen fusion compute json failed. node full name: "
                   << compute_node->fullname_with_scope();
      return false;
    }
    compute_json[kJOriName] = {fusion_scope_info.full_name};
    compute_list.push_back(compute_json);
  }
  // FusionDataType fusion_data_type: speceial process json desc output shape [kFusionAddN, kFusionReLUGradV2]
  GenDataJson(compute_nodes, compute_list, fusion_json, spec_data_input);
  (*fusion_json).insert((*fusion_json).end(), compute_list.begin(), compute_list.end());
  MS_LOG(INFO) << "End";
  return true;
}

bool FusionBuildTbeJsonCreator::CheckInput(const FusionScopeInfo &fusion_scope_info) {
  MS_LOG(INFO) << "Start";
  auto input_nodes = fusion_scope_info.input_nodes;
  auto compute_nodes = fusion_scope_info.compute_nodes;
  size_t input_size = 0;
  for (const auto &compute_node : compute_nodes) {
    MS_EXCEPTION_IF_NULL(compute_node);
    auto ccompute_node = compute_node->cast<CNodePtr>();
    if (ccompute_node == nullptr) {
      MS_LOG(WARNING) << "Fusion error: fusion compute node must be cnode, but the node is "
                      << ccompute_node->DebugString();
      return false;
    }
    for (size_t i = 1; i < ccompute_node->inputs().size(); ++i) {
      auto input = ccompute_node->input(i);
      auto find_iter = std::find(input_nodes.begin(), input_nodes.end(), input);
      if (find_iter != input_nodes.end()) {
        input_size++;
      }
    }
  }
  if (input_nodes.size() != input_size) {
    MS_LOG(WARNING) << "Fusion error: fusion scope error, compute node input size:" << input_size
                    << ", input nodes num:" << input_nodes.size();
    return false;
  }
  MS_LOG(INFO) << "End";
  return true;
}

bool FusionBuildTbeJsonCreator::GenDataJson(const std::vector<AnfNodePtr> &compute_nodes,
                                            const std::vector<nlohmann::json> &compute_json,
                                            std::vector<nlohmann::json> *op_list_json,
                                            const ANodeFusionDataTypeMap &spec_data_input) {
  MS_EXCEPTION_IF_NULL(op_list_json);
  MS_LOG(INFO) << "Start.";
  std::vector<std::string> compute_nodes_fullname;
  std::transform(compute_nodes.begin(), compute_nodes.end(), back_inserter(compute_nodes_fullname),
                 [](const AnfNodePtr &node) { return node->fullname_with_scope(); });
  for (size_t i = 0; i < compute_nodes.size(); i++) {
    auto inputs_desc = GetJsonValue<std::vector<nlohmann::json>>(compute_json.at(i), kJInputDesc);
    for (const auto &input_desc : inputs_desc) {
      if (std::find(compute_nodes_fullname.begin(), compute_nodes_fullname.end(),
                    GetJsonValue<std::string>(input_desc, kJName)) != compute_nodes_fullname.end()) {
        continue;
      }
      nlohmann::json data_json;
      nlohmann::json output_desc = input_desc;
      std::vector<nlohmann::json> output_desc_list;
      if (input_desc.find(kJOriShape) != input_desc.end()) {
        TbeAdapter::FusionDescJsonPass(compute_nodes[i], &output_desc, spec_data_input);
      }
      output_desc_list.push_back(output_desc);
      data_json[kJName] = GetJsonValue<std::string>(input_desc, kJName);
      data_json[kJType] = kJData;
      data_json[kJOutputDesc] = output_desc_list;
      (*op_list_json).push_back(data_json);
    }
  }
  MS_LOG(INFO) << "End.";
  return true;
}

bool FusionBuildTbeJsonCreator::GenComputeJson(const mindspore::AnfNodePtr &compute_node,
                                               nlohmann::json *compute_op_str, size_t *index) {
  MS_EXCEPTION_IF_NULL(compute_node);
  MS_LOG(INFO) << "Start.";
  auto cnode = compute_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  // gen input desc
  std::vector<nlohmann::json> input_desc_list;
  if (!GenComputeInputJson(cnode, &input_desc_list, index)) {
    MS_LOG(INFO) << "Fusion Error: gen fusion input desc failed, node full name: " << cnode->fullname_with_scope();
    return false;
  }
  (*compute_op_str)[kJInputDesc] = input_desc_list;
  // gen output desc
  std::vector<nlohmann::json> output_desc_list;
  std::vector<nlohmann::json> output_data_desc_list;
  if (!GenComputeOutputJson(cnode, &output_desc_list, &output_data_desc_list)) {
    MS_LOG(INFO) << "Fusion Error: gen fusion output desc failed, node full name: " << cnode->fullname_with_scope();
    return false;
  }
  (*compute_op_str)[kJOutputDataDesc] = output_data_desc_list;
  (*compute_op_str)[kJOutputDesc] = output_desc_list;
  // gen common desc
  GenOtherJson(cnode, compute_op_str);
  MS_LOG(INFO) << "End.";
  return true;
}

bool FusionBuildTbeJsonCreator::GenComputeInputJson(const mindspore::CNodePtr &cnode,
                                                    std::vector<nlohmann::json> *input_desc_list, size_t *index) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(input_desc_list);
  MS_EXCEPTION_IF_NULL(index);
  std::vector<nlohmann::json> input_desc_list_tmp = {};
  auto op_name = AnfAlgo::GetCNodeName(cnode);
  bool is_dynamic_input = AnfAlgo::HasNodeAttr(kAttrDynInputSizes, cnode);
  if (is_dynamic_input) {
    MS_LOG(INFO) << op_name << " has dynamic input.";
    if (!CheckDynamicInput(cnode)) {
      return false;
    }
  }
  size_t input_index = 0;
  for (size_t i = 1; i < cnode->inputs().size(); ++i) {
    auto input = cnode->input(i);
    if (HasAbstractMonad(input)) {
      continue;
    }
    auto kernel_idx = AnfAlgo::VisitKernel(input, 0);
    nlohmann::json input_desc;
    GenDescJson(kernel_idx.first, kernel_idx.second, kernel_idx.second, &input_desc);
    if (is_dynamic_input) {
      input_desc[kJDynIndex] = (i - 1);
    }
    input_desc_list_tmp.emplace_back(input_desc);
    input_index++;
  }
  std::vector<size_t> inputs_tensor_num;
  auto op_info = tbe::TbeDynamicShapeUtil::FindOp(op_name, cnode);
  GetInputsRealNum(cnode, op_info->inputs_ptr(), &inputs_tensor_num);
  size_t need_input_num = std::accumulate(inputs_tensor_num.begin(), inputs_tensor_num.end(), static_cast<size_t>(0));

  for (size_t i = input_index; i < need_input_num; ++i) {
    nlohmann::json optional_input_desc;
    optional_input_desc[kJName] = std::string(kOptional) + std::to_string(*index);
    optional_input_desc[kJShape] = kJNull;
    optional_input_desc[kJDataType] = 0;
    (*index)++;
    input_desc_list_tmp.emplace_back(optional_input_desc);
  }

  TbeAdapter::InputOrderPass<nlohmann::json>(op_name, input_desc_list_tmp, input_desc_list);
  return true;
}

bool FusionBuildTbeJsonCreator::CheckDynamicInput(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  if (!AnfAlgo::HasNodeAttr(kAttrDynInputSizes, cnode)) {
    MS_LOG(INFO) << "Fusion error: cnode [ " << AnfAlgo::GetCNodeName(cnode) << "] has not attr dyn_input_sizes.";
    return false;
  }
  // for dynamic input number, dyn_input_sizes has the info of dynamic input num for each input.
  auto dyn_input_sizes = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(cnode, kAttrDynInputSizes);
  if (dyn_input_sizes.size() != 1) {
    MS_LOG(INFO) << "Fusion error: fusion build not support dynamic input size > 1";
    return false;
  }
  auto real_input_size = cnode->inputs().size() - 1;
  if (LongToSize(dyn_input_sizes[0]) != real_input_size) {
    MS_LOG(INFO) << "Fusion error: dyn_input_size" << dyn_input_sizes[0] << "not equal real_input_size"
                 << real_input_size;
    return false;
  }
  return true;
}

bool FusionBuildTbeJsonCreator::GenComputeOutputJson(const mindspore::CNodePtr &cnode,
                                                     std::vector<nlohmann::json> *output_desc_list,
                                                     std::vector<nlohmann::json> *output_data_desc_list) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(output_desc_list);
  MS_EXCEPTION_IF_NULL(output_data_desc_list);
  auto output_size = AnfAlgo::GetOutputTensorNum(cnode);
  if (AnfAlgo::HasNodeAttr(kAttrOutputUsedNum, cnode)) {
    auto output_used_nums = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(cnode, kAttrOutputUsedNum);
    if (output_used_nums.size() != output_size) {
      MS_LOG(INFO) << "Fusion error: [" << AnfAlgo::GetCNodeName(cnode) << " ]'s output tenor num(" << output_size
                   << ")"
                   << " is not match output used num(" << output_used_nums.size() << ")";
      return false;
    }
    auto desc_output_index = GetDescOutputIndex(output_used_nums);
    for (size_t i = 0; i < output_size; ++i) {
      MS_LOG(INFO) << "Fusion index: " << i << ", desc_output_index: " << desc_output_index[i];
      nlohmann::json output_desc;
      nlohmann::json output_data_desc;
      GenOutputDescJson(cnode, i, desc_output_index[i], &output_desc, &output_data_desc);
      output_data_desc_list->emplace_back(output_data_desc);
      output_desc_list->emplace_back(output_desc);
    }
    for (size_t j = output_size; j < desc_output_index.size(); ++j) {
      MS_LOG(INFO) << "Fusion index: " << j << ", desc_output_index: " << desc_output_index[j];
      nlohmann::json output_desc;
      GenReusedOutputDesc(cnode, j, desc_output_index[j], &output_desc, output_size);
      output_desc_list->emplace_back(output_desc);
    }
  } else {
    for (size_t i = 0; i < output_size; ++i) {
      nlohmann::json output_desc;
      nlohmann::json output_data_desc;
      GenOutputDescJson(cnode, i, i, &output_desc, &output_data_desc);
      output_data_desc_list->emplace_back(output_data_desc);
      output_desc_list->emplace_back(output_desc);
    }
  }
  return true;
}

void FusionBuildTbeJsonCreator::GenOutputDescJson(const AnfNodePtr &anf_node, size_t node_out_idx,
                                                  size_t desc_output_idx, nlohmann::json *output_desc,
                                                  nlohmann::json *output_data_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(output_desc);
  MS_EXCEPTION_IF_NULL(output_data_desc);
  GenDescJson(anf_node, node_out_idx, desc_output_idx, output_desc);
  *output_data_desc = *output_desc;
  (*output_data_desc)[kJDtype] = GetJsonValue<std::string>(*output_desc, kJDataType);
  output_data_desc->erase(kJDataType);
  output_data_desc->erase(kJName);
}

void FusionBuildTbeJsonCreator::GenReusedOutputDesc(const AnfNodePtr &anf_node, size_t index, size_t output_index,
                                                    nlohmann::json *output_desc, size_t out_size) {
  std::string output_desc_name = anf_node->fullname_with_scope() + "_" + std::to_string(index);
  (*output_desc)[kJName] = output_desc_name;
  (*output_desc)[kJOutputIndex] = output_index;
  std::vector<size_t> shape;
  (*output_desc)[kJShape] = shape;
  (*output_desc)[kJDataType] = tbe::TypeIdToString(AnfAlgo::GetOutputDeviceDataType(anf_node, out_size - 1));
}

std::vector<size_t> FusionBuildTbeJsonCreator::GetDescOutputIndex(const std::vector<int64_t> &output_used_nums) {
  std::vector<size_t> desc_output_index = {};
  for (size_t idx = 0; idx < output_used_nums.size(); ++idx) {
    desc_output_index.emplace_back(idx);
    if (output_used_nums[idx] > 1) {
      desc_output_index.emplace_back(idx);
    }
  }
  return desc_output_index;
}

void FusionBuildTbeJsonCreator::GenOtherJson(const mindspore::CNodePtr &cnode, nlohmann::json *compute_op_str) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(compute_op_str);
  auto origin_type = AnfAlgo::GetCNodeName(cnode);
  // replace special op type for buffer fusion op
  (*compute_op_str)[kJType] = TbeAdapter::GetRealOpType(origin_type);
  GenComputeCommonJson(cnode, compute_op_str);
}

void SelectTbeJsonCreator::FilterAttrs(const AnfNodePtr &anf_node, std::vector<OpAttrPtr> *attrs_ptr) {
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_EXCEPTION_IF_NULL(attrs_ptr);

  static std::map<std::string, std::string> node_attr_map = {{parallel::LAYER_NORM, "epsilon"}};
  auto op_name = AnfAlgo::GetCNodeName(anf_node);
  for (auto attr_iter = attrs_ptr->begin(); attr_iter < attrs_ptr->end(); attr_iter++) {
    auto attr_name = (*attr_iter)->name();
    auto result = std::find_if(node_attr_map.begin(), node_attr_map.end(),
                               [&](const std::pair<std::string, std::string> &node_attr) {
                                 return (node_attr.first == op_name) && (node_attr.second == attr_name);
                               });
    if (result != node_attr_map.end()) {
      MS_LOG(INFO) << "Filter node [ " << op_name << " ]'s attr [ " << attr_name << " ].";
      attr_iter = attrs_ptr->erase(attr_iter);
    }
  }
}

void SelectTbeJsonCreator::GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                                       nlohmann::json *output_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesCommonJson(output_desc);
  std::vector<int64_t> shape;
  std::vector<int64_t> ori_shape;
  AnfAlgo::GetRealDynamicShape(AnfAlgo::GetOutputInferShape(anf_node, node_out_idx), NOT_NULL(&ori_shape));
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }
  shape = ori_shape;

  auto def_format = IsNeedChangeDefaultFormat(anf_node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
  auto format = def_format;

  (*output_desc)[kJDataType] = tbe::TypeIdToString(AnfAlgo::GetOutputInferDataType(anf_node, node_out_idx));
  (*output_desc)[kJFormat] = format;
  (*output_desc)[kJOriFormat] = def_format;
  (*output_desc)[kJOriShape] = ori_shape;
  (*output_desc)[kJShape] = shape;
  (*output_desc)[kJOutputIndex] = desc_output_idx;
}

void SelectTbeJsonCreator::GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index,
                                            nlohmann::json *input_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesCommonJson(input_desc);
  auto shape = AnfAlgo::GetPrevNodeOutputInferShape(anf_node, real_input_index);
  if (shape.empty()) {
    shape.emplace_back(1);
  }
  auto ori_shape = shape;

  auto def_format = IsNeedChangeDefaultFormat(anf_node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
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

void CheckTbeJsonCreator::GenDescJson(const AnfNodePtr &anf_node, size_t node_out_idx, size_t desc_output_idx,
                                      nlohmann::json *output_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesCommonJson(output_desc);
  std::vector<int64_t> shape;
  std::vector<int64_t> ori_shape;
  AnfAlgo::GetRealDynamicShape(AnfAlgo::GetOutputInferShape(anf_node, node_out_idx), NOT_NULL(&ori_shape));
  if (ori_shape.empty()) {
    ori_shape.emplace_back(1);
  }
  shape = ori_shape;
  auto def_format = IsNeedChangeDefaultFormat(anf_node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
  auto format = AnfAlgo::GetOutputFormat(anf_node, node_out_idx);
  format = TbeAdapter::FormatPass(format, ori_shape.size());

  (*output_desc)[kJDataType] = tbe::TypeIdToString(AnfAlgo::GetOutputDeviceDataType(anf_node, node_out_idx));
  (*output_desc)[kJFormat] = format;
  (*output_desc)[kJOriFormat] = def_format;
  (*output_desc)[kJOriShape] = ori_shape;
  (*output_desc)[kJShape] = shape;
  (*output_desc)[kJOutputIndex] = desc_output_idx;
}

void CheckTbeJsonCreator::GenInputDescJson(const AnfNodePtr &anf_node, size_t real_input_index,
                                           nlohmann::json *input_desc) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GenDesCommonJson(input_desc);
  auto shape = AnfAlgo::GetPrevNodeOutputInferShape(anf_node, real_input_index);
  if (shape.empty()) {
    shape.emplace_back(1);
  }
  auto ori_shape = shape;

  auto def_format = IsNeedChangeDefaultFormat(anf_node) ? kOpFormat_NCDHW : kOpFormat_NCHW;
  auto format = AnfAlgo::GetInputFormat(anf_node, real_input_index);
  format = TbeAdapter::FormatPass(format, ori_shape.size());
  (*input_desc)[kJDtype] = tbe::TypeIdToString(AnfAlgo::GetInputDeviceDataType(anf_node, real_input_index));
  (*input_desc)[kJDataType] = GetJsonValue<std::string>(*input_desc, kJDtype);
  (*input_desc)[kJOriShape] = ori_shape;
  (*input_desc)[kJOriFormat] = def_format;
  (*input_desc)[kJShape] = shape;
  (*input_desc)[kJFormat] = format;
  (*input_desc)[kJValid] = true;
  (*input_desc)[kJRange] = tbe::TbeDynamicShapeUtil::GetInputDynamicRange(anf_node, real_input_index, format);
}
}  // namespace mindspore::kernel
