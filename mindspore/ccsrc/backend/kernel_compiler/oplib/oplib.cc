/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/oplib/oplib.h"
#include <memory>
#include <map>
#include <fstream>
#include <unordered_set>
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "mindspore/ccsrc/utils/file_utils.h"
#include "backend/kernel_compiler/oplib/op_transform.h"
#include "backend/kernel_compiler/tbe/tbe_utils.h"

namespace mindspore {
namespace kernel {
constexpr auto kImplyType = "imply_type";
constexpr auto kOpName = "op_name";
constexpr auto kFusionType = "fusion_type";
constexpr auto kKernelName = "kernel_name";
constexpr auto kReshapeType = "reshape_type";
constexpr auto kValueDepend = "value_depend";
constexpr auto kOpPattern = "op_pattern";
constexpr auto kIsDynamicFormat = "is_dynamic_format";
constexpr auto kDynamicFormat = "dynamicFormat";
constexpr auto kFormatAgnostic = "formatAgnostic";
constexpr auto kNeedCheckSupported = "need_check_supported";
constexpr auto kBroadcast = "broadcast";
constexpr auto kReduce = "reduce";
constexpr auto kDynamicShape = "dynamic_shape";
constexpr auto kDynamicCompileStatic = "dynamic_compile_static";
constexpr auto kDtypeFormat = "dtype_format";
constexpr auto kAttr = "attr";
constexpr auto kIputs = "inputs";
constexpr auto kOutputs = "outputs";
constexpr auto kAiCPU = "AiCPU";
constexpr auto kAiCore = "AiCore";
constexpr auto kCUDA = "CUDA";
constexpr auto kTbe = "TBE";
constexpr auto kAkg = "AKG";
constexpr auto kCpu = "CPU";
constexpr auto kGpu = "GPU";
constexpr auto kName = "name";
constexpr auto kParamType = "param_type";
constexpr auto kDtype = "dtype";
constexpr auto kType = "type";
constexpr auto kValue = "value";
constexpr auto kDefaultValue = "default_value";
constexpr auto kIndex = "index";
constexpr auto kFormat = "format";
constexpr auto kNeedCompile = "need_compile";
constexpr auto kShape = "shape";
constexpr auto kProcessor = "processor";

constexpr auto kTBE_IMPL_PATH = "TBE_IMPL_PATH";
constexpr auto kJsonOp = "op";
constexpr auto kJsonName = "name";
constexpr auto kJsonNeedCheckSupport = "needCheckSupport";
constexpr auto kJsonDynamicShapeSupport = "dynamicShapeSupport";
constexpr auto kJsonDynamicFormat = "dynamicFormat";
constexpr auto kJsonUnKnlownShapeFormat = "unknownshape_fomat";
constexpr auto kJsonAttr = "attr";
constexpr auto kJsonParamType = "paramType";
constexpr auto kJsonValue = "value";
constexpr auto kJsonDefaultValue = "defaultValue";
constexpr auto kJsonInput = "input";
constexpr auto kJsonOutput = "output";
constexpr auto kJsonDtype = "dtype";
constexpr auto kJsonType = "type";
constexpr auto kJsonFormat = "format";
constexpr auto kJsonShape = "shape";
constexpr auto kJsonReshapeType = "reshapeType";
constexpr auto kJsonNeedCompile = "needCompile";
constexpr auto kJsonAttrPrefix = "attr_";
constexpr auto kJsonAttrPrefixLen = 5;
constexpr auto kJsonSplitChar = ",";
constexpr auto kJsonFormatFRACTALZ = "FRACTAL_Z";
constexpr auto kJsonFormatFracZ = "FracZ";
constexpr auto kJsonFormatNCHW = "NCHW";
constexpr auto kJsonFormatND = "ND";
constexpr auto kJsonFormatDefaultFormat = "DefaultFormat";
constexpr auto kJsonListUInt64 = "listUInt64";
constexpr auto kTBEConv2DBackpropInput = "Conv2DBackpropInputD";
constexpr auto kTBEConv2DBackpropFilter = "Conv2DBackpropFilterD";
constexpr auto kTBEApplyCenteredRMSProp = "ApplyCenteredRMSPropD";
constexpr auto kTBEDynamicRNN = "DynamicRNN";
constexpr auto kTBESpaceToBatchD = "SpaceToBatchD";
constexpr auto kTBESpaceToBatchNDD = "SpaceToBatchNDD";
constexpr auto kTBEBatchToSpaceD = "BatchToSpaceD";
constexpr auto kTBEBatchToSpaceNDD = "BatchToSpaceNDD";
constexpr auto kTBEInput3 = "input3";
constexpr auto kTBEPaddings = "paddings";
constexpr auto kTBECrops = "crops";
constexpr auto kJsonBFloat16 = "bfloat16";
constexpr auto kJsonTypeListListInt = "listListInt";

std::multimap<std::string, std::shared_ptr<OpInfo>> OpLib::op_info_;
const std::map<std::string, std::string> soc_version_map = {
  {"Ascend910A", "ascend910"},
  {"Ascend920A", "ascend920"},
  {"Ascend610A", "ascend610"},
  {"Ascend310A", "ascend310"},
};
const std::unordered_set<std::string> InvalidTBEOp = {kReshapeOpName};
const std::unordered_set<std::string> UselessDtype = {kJsonBFloat16};
const std::unordered_set<std::string> input_order_adjusted_ops = {kTBEConv2DBackpropInput,
                                                                  kTBEConv2DBackpropFilter,
                                                                  kLogSoftmaxGradOpName,
                                                                  kLayerNormGradOpName,
                                                                  kLayerNormXBackpropOpName,
                                                                  kLayerNormXBackpropV2OpName,
                                                                  kLayerNormBetaGammaBackpropOpName,
                                                                  kTBEApplyCenteredRMSProp};

static std::string ImplTypeToStr(OpImplyType impl_type) {
  switch (impl_type) {
    case kTBE:
      return kTbe;
    case kAKG:
      return kAkg;
    case kAICPU:
      return kAiCPU;
    case kCPU:
      return kCpu;
    case kGPU:
      return kGpu;
    default:
      return "unknown";
  }
}

static bool ToBool(const std::string &bool_str) {
  if (bool_str == "true") {
    return true;
  } else {
    return false;
  }
}

static std::string SplitName(const std::string &op_name) {
  std::string kernel_name;
  for (size_t i = 0; i < op_name.size(); i++) {
    if (isupper(op_name[i]) != 0) {
      if (i == 0) {
        kernel_name += std::tolower(op_name[i]);
      } else {
        kernel_name += "_";
        kernel_name += std::tolower(op_name[i]);
      }
    } else {
      kernel_name += op_name[i];
    }
  }
  return kernel_name;
}

std::string OpLib::GetOpInfo(const nlohmann::json &op, const std::string &key, const char *default_value) {
  if (op.find(key) != op.end()) {
    std::string str_return = op.at(key).begin().value();
    return str_return;
  } else {
    std::string default_str(default_value);
    return default_str;
  }
}

void OpLib::SetTBESpecificInfo(const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &op_value,
                               const std::string &op_name) {
  MS_EXCEPTION_IF_NULL(op_info);
  OpImplyType imply_type = kTBE;
  std::string impl_path;
  op_info->set_op_name(op_name);
  op_info->set_impl_path(impl_path);
  op_info->set_imply_type(imply_type);
  op_info->set_dynamic_shape(ToBool(GetOpInfo(op_value, kJsonDynamicShapeSupport, "false")));
  op_info->set_is_dynamic_format(ToBool(GetOpInfo(op_value, kJsonDynamicFormat, "false")));
  op_info->set_need_check_supported(ToBool(GetOpInfo(op_value, kJsonNeedCheckSupport, "false")));
  if (tbe_kernel_name_map.find(op_name) != tbe_kernel_name_map.end()) {
    op_info->set_kernel_name(tbe_kernel_name_map.at(op_name));
  } else {
    op_info->set_kernel_name(SplitName(op_name));
  }
  if (tbe_fusion_type.find(op_name) != tbe_fusion_type.end()) {
    op_info->set_fusion_type(tbe_fusion_type.at(op_name));
  }
  const std::map<std::string, kernel::OpPattern> kOpPatternMap = {
    {kFormatAgnostic, kFormatAgnosticPattern}, {kBroadcast, kBroadcastPattern}, {kReduce, kReducePattern}};
  if (op_value.find(kJsonOp) != op_value.end()) {
    std::string op_pattern = op_value.at(kJsonOp).begin().value();
    auto find_iter = kOpPatternMap.find(op_pattern);
    if (find_iter == kOpPatternMap.end()) {
      if (!op_pattern.empty()) {
        MS_LOG(WARNING) << "Op pattern set value error: " << op_pattern;
      }
      op_info->set_op_pattern(kCommonPattern);
    } else {
      op_info->set_op_pattern(find_iter->second);
    }
  }
}

void OpLib::SplitString(const std::string &str, const std::shared_ptr<std::vector<std::string>> &str_list_ptr,
                        const char *split_string, const char *str_prefix) {
  auto str_s = str + split_string;
  size_t pos = str_s.find(split_string);
  while (pos != std::string::npos) {
    std::string str_temp = str_s.substr(0, pos);
    int s = str_temp.find_first_not_of(" ");
    int e = str_temp.find_last_not_of(" ");
    str_temp = str_temp.substr(s, e - s + 1);
    str_list_ptr->push_back(str_prefix + str_temp);
    str_s = str_s.substr(pos + 1, str_s.size());
    pos = str_s.find(split_string);
  }
}

void OpLib::SetTBEAttrSingle(const std::string &attr_name, const nlohmann::json &attr_map,
                             const std::shared_ptr<OpAttr> &op_attr) {
  op_attr->set_name(attr_name);
  SetValue<OpAttr>(attr_map, kJsonType, op_attr, &OpAttr::set_type);
  SetValue<OpAttr>(attr_map, kJsonValue, op_attr, &OpAttr::set_value);
  SetValue<OpAttr>(attr_map, kJsonDefaultValue, op_attr, &OpAttr::set_default_value);
}

void OpLib::SetTBEAttrDefaultValue(const std::string &op_name, const std::shared_ptr<OpAttr> &op_attr,
                                   const std::string &attr_name) {
  if (tbe_op_default_value.find(op_name) != tbe_op_default_value.end()) {
    for (auto &attr_str : tbe_op_default_value.at(op_name)) {
      if (attr_str[0] == attr_name) {
        op_attr->set_default_value(attr_str[1]);
      }
    }
  }
  if (op_name == kAtomicAddrCleanOpName) {
    op_attr->set_type(kJsonListUInt64);
  }
}

bool OpLib::SetTBEAttr(const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &op_value) {
  MS_EXCEPTION_IF_NULL(op_info);
  bool ret = true;
  try {
    if (op_attr_map.find(op_info->op_name()) != op_attr_map.end()) {
      std::string front_attr = op_attr_map.at(op_info->op_name()).at(0);
      std::string tbe_attr = op_attr_map.at(op_info->op_name()).at(1);
      std::shared_ptr<std::vector<std::string>> front_attr_list_ptr = std::make_shared<std::vector<std::string>>();
      std::shared_ptr<std::vector<std::string>> tbe_attr_list_ptr = std::make_shared<std::vector<std::string>>();
      SplitString(front_attr, front_attr_list_ptr, kJsonSplitChar, "");
      SplitString(tbe_attr, tbe_attr_list_ptr, kJsonSplitChar, kJsonAttrPrefix);
      if (front_attr_list_ptr->size() != tbe_attr_list_ptr->size()) {
        MS_LOG(ERROR) << "op " << op_info->op_name() << " front attributes list size: " << front_attr_list_ptr->size()
                      << " is not equal to tbe attributes list size: " << tbe_attr_list_ptr->size();
        return false;
      }
      for (size_t index = 0; index < front_attr_list_ptr->size(); index++) {
        std::shared_ptr<OpAttr> op_attr = std::make_shared<OpAttr>();
        nlohmann::json attr_map = op_value.at(tbe_attr_list_ptr->at(index));
        SetTBEAttrSingle(front_attr_list_ptr->at(index), attr_map, op_attr);
        SetTBEAttrDefaultValue(op_info->op_name(), op_attr, front_attr_list_ptr->at(index));
        // SpaceToBatch and SpaceToBatchND
        if ((op_info->op_name() == kTBESpaceToBatchNDD || op_info->op_name() == kTBESpaceToBatchD) &&
            front_attr_list_ptr->at(index) == kTBEPaddings) {
          op_attr->set_type(kJsonTypeListListInt);
        }
        // BatchToSpace and BatchToSpaceND
        if ((op_info->op_name() == kTBEBatchToSpaceNDD || op_info->op_name() == kTBEBatchToSpaceD) &&
            front_attr_list_ptr->at(index) == kTBECrops) {
          op_attr->set_type(kJsonTypeListListInt);
        }
        op_info->add_attrs_ptr(op_attr);
      }
    } else {
      if (op_value.find(kJsonAttr) != op_value.end()) {
        std::string attr_str = op_value.at(kJsonAttr).begin().value();
        std::shared_ptr<std::vector<std::string>> attr_list_ptr = std::make_shared<std::vector<std::string>>();
        SplitString(attr_str, attr_list_ptr, kJsonSplitChar, kJsonAttrPrefix);
        for (const auto &attr : *attr_list_ptr) {
          std::shared_ptr<OpAttr> op_attr = std::make_shared<OpAttr>();
          auto attr_name = attr.substr(kJsonAttrPrefixLen, attr.size());
          nlohmann::json attr_map = op_value.at(attr);
          SetTBEAttrSingle(attr_name, attr_map, op_attr);
          SetTBEAttrDefaultValue(op_info->op_name(), op_attr, attr_name);
          op_info->add_attrs_ptr(op_attr);
        }
      }
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Set TBEOp Attr failed:" << e.what();
    ret = false;
  }
  return ret;
}

void OpLib::GetInputOutputList(const nlohmann::json &op_value,
                               const std::shared_ptr<std::vector<std::string>> &io_list_ptr, const char *json_key) {
  int index = 0;
  while (op_value.find(json_key + std::to_string(index)) != op_value.end()) {
    io_list_ptr->emplace_back(json_key + std::to_string(index));
    ++index;
  }
}

void OpLib::FormatNameAdjust(const std::shared_ptr<std::vector<std::string>> &format_ptr) {
  for (size_t i = 0; i < format_ptr->size(); i++) {
    if (format_ptr->at(i) == kJsonFormatFRACTALZ) {
      format_ptr->at(i) = kJsonFormatFracZ;
    }
    if (format_ptr->at(i) == kJsonFormatNCHW || format_ptr->at(i) == kJsonFormatND) {
      format_ptr->at(i) = kJsonFormatDefaultFormat;
    }
  }
}

void OpLib::FilterUselessDtype(const std::shared_ptr<std::vector<std::string>> &dtype_ptr,
                               const std::shared_ptr<std::vector<std::string>> &format_ptr) {
  auto length = dtype_ptr->size();
  size_t i = 0;
  while (i < length) {
    if (UselessDtype.find(dtype_ptr->at(i)) != UselessDtype.end()) {
      dtype_ptr->erase(dtype_ptr->begin() + i);
      format_ptr->erase(format_ptr->begin() + i);
      length--;
    } else {
      i++;
    }
  }
}

bool OpLib::SetTBEInputOutput(const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &op_value, OpIOType io_type,
                              const std::vector<std::string> &io_list) {
  MS_EXCEPTION_IF_NULL(op_info);
  bool ret = true;
  try {
    int index = 0;
    for (const auto &io_name : io_list) {
      nlohmann::json op_io_value = op_value.at(io_name);
      std::shared_ptr<OpIOInfo> op_io = std::make_shared<OpIOInfo>();
      MS_EXCEPTION_IF_NULL(op_io);
      op_io->set_index(index);
      SetValue<OpIOInfo>(op_io_value, kJsonName, op_io, &OpIOInfo::set_name);
      SetValue<OpIOInfo>(op_io_value, kJsonParamType, op_io, &OpIOInfo::set_param_type);
      SetValue<OpIOInfo>(op_io_value, kJsonShape, op_io, &OpIOInfo::set_shape);
      SetValue<OpIOInfo>(op_io_value, kJsonReshapeType, op_io, &OpIOInfo::set_reshape_type);
      if (op_io_value.find(kJsonNeedCompile) != op_io_value.end()) {
        op_io->set_need_compile(ToBool(op_io_value.at(kJsonNeedCompile)));
      }
      std::shared_ptr<std::vector<std::string>> dtype_ptr = std::make_shared<std::vector<std::string>>();
      std::shared_ptr<std::vector<std::string>> format_ptr = std::make_shared<std::vector<std::string>>();
      std::shared_ptr<std::vector<std::string>> dynamic_format_ptr = std::make_shared<std::vector<std::string>>();
      if (op_io_value.find(kJsonDtype) != op_io_value.end()) {
        std::string format_str = op_io_value.at(kJsonDtype);
        SplitString(format_str, dtype_ptr, kJsonSplitChar, "");
      }
      if (op_io_value.find(kJsonFormat) != op_io_value.end()) {
        std::string format_str = op_io_value.at(kJsonFormat);
        SplitString(format_str, format_ptr, kJsonSplitChar, "");
      } else {
        for (size_t i = 0; i < dtype_ptr->size(); i++) {
          format_ptr->emplace_back("");
        }
      }
      FormatNameAdjust(format_ptr);
      FilterUselessDtype(dtype_ptr, format_ptr);
      // DynamicRNN
      if (op_info->op_name() == kTBEDynamicRNN && io_name == kTBEInput3) {
        dtype_ptr->at(0) = "";
        dtype_ptr->at(1) = "";
        format_ptr->at(0) = kJsonFormatDefaultFormat;
        format_ptr->at(1) = kJsonFormatDefaultFormat;
      }
      if (op_value.find(kJsonDynamicShapeSupport) != op_value.end()) {
        if (op_io_value.find(kJsonUnKnlownShapeFormat) != op_io_value.end()) {
          std::string dynamic_format_str = op_io_value.at(kJsonUnKnlownShapeFormat);
          SplitString(dynamic_format_str, dynamic_format_ptr, kJsonSplitChar, "");
        } else {
          *dynamic_format_ptr = *format_ptr;
        }
      }
      op_io->set_dtypes(*dtype_ptr);
      op_io->set_formats(*format_ptr);
      op_io->set_dynamic_formats(*dynamic_format_ptr);

      if (io_type == kInput) {
        op_info->add_inputs_ptr(op_io);
      } else if (io_type == kOutput) {
        op_info->add_outputs_ptr(op_io);
      }
      index++;
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Set TBEOp input and output failed:" << e.what();
    ret = false;
  }
  return ret;
}

void OpLib::InputOrderAdjust(const std::string &op_name,
                             const std::shared_ptr<std::vector<std::string>> &input_list_ptr) {
  if (input_order_adjusted_ops.find(op_name) != input_order_adjusted_ops.end()) {
    std::vector<std::string> inputs_json_adjust;
    if (op_name == kApplyCenteredRMSPropOpName) {
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex0));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex1));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex2));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex3));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex8));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex4));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex5));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex6));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex7));
    } else {
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex1));
      inputs_json_adjust.push_back(input_list_ptr->at(kIndex0));
      for (size_t i = 2; i < input_list_ptr->size(); ++i) {
        inputs_json_adjust.push_back(input_list_ptr->at(i));
      }
    }
    *input_list_ptr = inputs_json_adjust;
  }
}

bool OpLib::SetTBEOp(nlohmann::json op_json) {
  for (auto it = op_json.begin(); it != op_json.end(); ++it) {
    std::shared_ptr<OpInfo> op_info = std::make_shared<OpInfo>();
    MS_EXCEPTION_IF_NULL(op_info);
    std::string op_name = it.key();
    MS_LOG(DEBUG) << "Start register tbe operator: " << op_name;
    nlohmann::json op_value = it.value();
    if (InvalidTBEOp.find(op_name) != InvalidTBEOp.end()) {
      continue;
    }
    SetTBESpecificInfo(op_info, op_value, op_name);
    if (!SetTBEAttr(op_info, op_value)) {
      MS_LOG(ERROR) << "Set TBEOp Attr failed";
      return false;
    }
    std::shared_ptr<std::vector<std::string>> input_list_ptr = std::make_shared<std::vector<std::string>>();
    std::shared_ptr<std::vector<std::string>> output_list_ptr = std::make_shared<std::vector<std::string>>();
    GetInputOutputList(op_value, input_list_ptr, kJsonInput);
    GetInputOutputList(op_value, output_list_ptr, kJsonOutput);
    InputOrderAdjust(op_name, input_list_ptr);
    if (!SetTBEInputOutput(op_info, op_value, kInput, *input_list_ptr)) {
      MS_LOG(ERROR) << "Set TBEOp Input failed";
      return false;
    }
    if (!SetTBEInputOutput(op_info, op_value, kOutput, *output_list_ptr)) {
      MS_LOG(ERROR) << "Set TBEOp Output failed";
      return false;
    }
    if (CheckRepetition(op_info)) {
      MS_LOG(WARNING) << "This op info has been already registered. op name: " << op_info->op_name()
                      << ", impl type: " << ImplTypeToStr(op_info->imply_type())
                      << ", impl path: " << op_info->impl_path();
      continue;
    }
    if (!GetRefInfo(op_info)) {
      MS_LOG(ERROR) << "GetRefInfo Failed";
      return false;
    }
    if (op_info->dynamic_shape()) {
      MS_LOG(INFO) << "register dynamic tbe operator: " << op_info->op_name();
      op_info_.emplace(op_info->op_name(), op_info);
      auto op_info_temp = std::make_shared<OpInfo>(*op_info);
      op_info_temp->set_dynamic_shape(false);
      op_info_.emplace(op_info->op_name(), op_info_temp);
    } else {
      MS_LOG(INFO) << "register tbe operator: " << op_info->op_name();
      op_info_.emplace(op_info->op_name(), op_info);
    }
  }
  return true;
}

bool OpLib::RegTbeOp(const std::string &soc_version) {
  static bool has_tbe_reg = false;
  if (has_tbe_reg) {
    return true;
  }
  has_tbe_reg = true;
  bool ret = false;
  MS_LOG(INFO) << "The sec version is:" << soc_version << ".";
  if (soc_version_map.find(soc_version) == soc_version_map.end()) {
    MS_LOG(ERROR) << "The soc version error";
    return false;
  }
  auto ktbe_impl_path = common::GetEnv(kTBE_IMPL_PATH);
  auto tbe_impl_path = FileUtils::GetRealPath(ktbe_impl_path.data());
  if (!tbe_impl_path.has_value()) {
    MS_LOG(ERROR) << "Get environment variable 'TBE_IMPL_PATH' failed, path=" << ktbe_impl_path;
    return false;
  }
  std::string local_ascend_path;
  if (tbe_impl_path.value().find("/opp") == std::string::npos) {
    MS_LOG(ERROR) << "get the directory of run package failed.";
    return false;
  } else {
    local_ascend_path = tbe_impl_path.value().substr(0, tbe_impl_path.value().find("/opp"));
  }
  auto json_path = local_ascend_path + "/opp/op_impl/built-in/ai_core/tbe/config/" + soc_version_map.at(soc_version) +
                   "/aic-" + soc_version_map.at(soc_version) + "-ops-info.json";
  auto real_json_path = FileUtils::GetRealPath(json_path.data());
  if (!real_json_path.has_value()) {
    MS_LOG(ERROR) << "Get aic-ascendxxx-ops-info.json failed, path=" << json_path;
    return false;
  }
  std::ifstream json_file(real_json_path.value());
  if (!json_file.is_open()) {
    MS_LOG(ERROR) << "Json file " << json_path << "open failed!";
    return false;
  }
  try {
    auto op_json = nlohmann::json::parse(json_file);
    ret = SetTBEOp(op_json);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "register tbe operators failed: " << e.what();
  }
  return ret;
}

bool OpLib::RegOp(const std::string &json_string, const std::string &impl_path) {
  bool ret = false;
  try {
    auto op_json = nlohmann::json::parse(json_string);
    std::string imply_type_string = op_json.at(kImplyType);
    std::string op_name = op_json.at(kOpName);
    if (imply_type_string == kTbe) {
      OpImplyType imply_type = kTBE;
      ret = DecodeOpInfo(op_json, imply_type, impl_path);
    } else if (imply_type_string == kAkg) {
      OpImplyType imply_type = kAKG;
      ret = DecodeOpInfo(op_json, imply_type, impl_path);
    } else if (imply_type_string == kAiCPU) {
      OpImplyType imply_type = kAICPU;
      ret = DecodeOpInfo(op_json, imply_type, impl_path);
    } else if (imply_type_string == kCpu) {
      OpImplyType imply_type = kCPU;
      ret = DecodeOpInfo(op_json, imply_type, impl_path);
    } else if (imply_type_string == kGpu) {
      OpImplyType imply_type = kGPU;
      ret = DecodeOpInfo(op_json, imply_type, impl_path);
    } else {
      MS_LOG(ERROR) << "Not support imply_type";
    }
    if (!ret) {
      MS_LOG(ERROR) << "RegOp failed: op_name: " << op_name << " imply_type " << imply_type_string;
    }
    auto soc_version = mindspore::kernel::tbe::TbeUtils::GetSocVersion();
    RegTbeOp(soc_version);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "get op json elements failed: " << e.what();
  }
  return ret;
}

void OpLib::DecodeTBESpecificInfo(const nlohmann::json &obj, const std::shared_ptr<OpInfo> &op_info) {
  const std::map<std::string, kernel::OpPattern> kOpPatternMap = {
    {kFormatAgnostic, kFormatAgnosticPattern}, {kBroadcast, kBroadcastPattern}, {kReduce, kReducePattern}};
  MS_EXCEPTION_IF_NULL(op_info);
  op_info->set_kernel_name(obj.at(kKernelName));
  op_info->set_need_check_supported(obj.at(kNeedCheckSupported));

  if (obj.find(kDynamicShape) != obj.end()) {
    op_info->set_dynamic_shape(obj.at(kDynamicShape));
  }

  if (obj.find(kDynamicCompileStatic) != obj.end()) {
    op_info->set_dynamic_compile_static_(obj.at(kDynamicCompileStatic));
  }

  if (obj.find(kIsDynamicFormat) != obj.end()) {
    op_info->set_is_dynamic_format(obj.at(kIsDynamicFormat));
  }

  if (obj.find(kOpPattern) != obj.end()) {
    std::string op_pattern = obj.at(kOpPattern);
    auto find_iter = kOpPatternMap.find(op_pattern);
    if (find_iter == kOpPatternMap.end()) {
      if (!op_pattern.empty()) {
        MS_LOG(WARNING) << "Op pattern set value error: " << op_pattern;
      }
      op_info->set_op_pattern(kCommonPattern);
    } else {
      op_info->set_op_pattern(find_iter->second);
    }
  }
}

void OpLib::DecodeAKGSpecificInfo(const nlohmann::json &obj, const std::shared_ptr<OpInfo> &op_info) {
  MS_EXCEPTION_IF_NULL(op_info);
  op_info->set_processor(obj.at(kProcessor));
}

bool OpLib::RegOpFromLocalInfo() {
  static bool has_load = false;
  if (has_load) {
    return true;
  }
  MS_LOG(INFO) << "Start";
  has_load = true;
  std::string dir = common::GetEnv("MINDSPORE_OP_INFO_PATH");
  if (dir.empty()) {
    MS_LOG(INFO) << "MindSpore op info path does not been set. use op info from python pass.";
    return true;
  }
  char real_path[PATH_MAX] = {0};
  if (dir.size() >= PATH_MAX) {
    MS_LOG(ERROR) << "Op info path is invalid: " << dir;
    return false;
  }
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, common::SafeCStr(dir), PATH_MAX) == nullptr) {
    MS_LOG(ERROR) << "Op info path is invalid: " << dir;
    return false;
  }
#else
  if (realpath(common::SafeCStr(dir), real_path) == nullptr) {
    MS_LOG(ERROR) << "Op info path is invalid: " << dir;
    return false;
  }
  if (strlen(real_path) >= PATH_MAX) {
    MS_LOG(ERROR) << "Op info path is invalid, the absolute path length is greater than PATH_MAX";
    return false;
  }
#endif
  MS_LOG(INFO) << "Start to read op info from local file.";
  std::ifstream file(real_path);
  if (!file.is_open()) {
    MS_LOG(ERROR) << "Find op info file failed.";
    return false;
  }
  std::string line;
  while (getline(file, line)) {
    if (!line.empty()) {
      (void)OpLib::RegOp(line, "");
    }
  }
  file.close();
  MS_LOG(INFO) << "End";
  return true;
}

bool OpLib::DecodeOpInfo(const nlohmann::json &obj, const mindspore::kernel::OpImplyType imply_type,
                         const std::string &impl_path) {
  std::shared_ptr<OpInfo> op_info = std::make_shared<OpInfo>();
  MS_EXCEPTION_IF_NULL(op_info);
  op_info->set_op_name(obj.at(kOpName));
  op_info->set_impl_path(impl_path);
  op_info->set_imply_type(imply_type);
  op_info->set_fusion_type(obj.at(kFusionType));
  if (imply_type == kTBE) {
    DecodeTBESpecificInfo(obj, op_info);
  } else if (imply_type == kAKG) {
    DecodeAKGSpecificInfo(obj, op_info);
  }
  auto attrs = obj.at(kAttr);
  for (const auto &attr : attrs) {
    if (!DecodeAttr(attr, imply_type, op_info)) {
      MS_LOG(ERROR) << "DecodeAttr Failed";
      return false;
    }
  }
  nlohmann::json dtype_format;
  if (obj.find(kDtypeFormat) != obj.end()) {
    dtype_format = obj.at(kDtypeFormat);
  }
  auto inputs = obj.at(kIputs);
  for (const auto &input : inputs) {
    if (!DecodeInputOutput(input, imply_type, kInput, op_info, dtype_format)) {
      MS_LOG(ERROR) << "DecodeInputOutput Failed";
      return false;
    }
  }
  auto outputs = obj.at(kOutputs);
  for (const auto &output : outputs) {
    if (!DecodeInputOutput(output, imply_type, kOutput, op_info, dtype_format)) {
      MS_LOG(ERROR) << "DecodeInputOutput Failed";
      return false;
    }
  }
  if (CheckRepetition(op_info)) {
    MS_LOG(WARNING) << "This op info has been already registered. op name: " << op_info->op_name()
                    << ", impl type: " << ImplTypeToStr(op_info->imply_type())
                    << ", impl path: " << op_info->impl_path();
    return true;
  }
  if (!GetRefInfo(op_info)) {
    MS_LOG(ERROR) << "GetRefInfo Failed";
    return false;
  }
  op_info_.emplace(op_info->op_name(), op_info);
  return true;
}

bool OpLib::DecodeAttr(const nlohmann::json &obj, const OpImplyType imply_type,
                       const std::shared_ptr<OpInfo> &op_info) {
  MS_EXCEPTION_IF_NULL(op_info);
  bool ret = true;
  try {
    std::shared_ptr<OpAttr> op_attr = std::make_shared<OpAttr>();
    MS_EXCEPTION_IF_NULL(op_attr);
    op_attr->set_name(obj.at(kName));
    if (imply_type != kAICPU) {
      op_attr->set_param_type(obj.at(kParamType));
    }
    op_attr->set_type(obj.at(kType));
    if (imply_type == kTBE) {
      op_attr->set_value(obj.at(kValue));
    }
    if (obj.find(kDefaultValue) != obj.end()) {
      op_attr->set_default_value(obj.at(kDefaultValue));
    }
    op_info->add_attrs_ptr(op_attr);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "DecodeAttr failed:" << e.what();
    ret = false;
  }
  return ret;
}

bool OpLib::DecodeDtypeFormat(const nlohmann::json &dtype_format, const std::shared_ptr<OpIOInfo> &op_io,
                              size_t index) {
  MS_EXCEPTION_IF_NULL(op_io);
  bool ret = true;
  try {
    std::vector<std::string> dtype;
    std::vector<std::string> format;
    for (const auto &it : dtype_format) {
      dtype.emplace_back(it[index][0]);
      format.emplace_back(it[index][1]);
    }
    op_io->set_dtypes(dtype);
    op_io->set_formats(format);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "DecodeDtypeFormat failed" << e.what();
    ret = false;
  }
  return ret;
}

bool OpLib::DecodeInputOutput(const nlohmann::json &obj, const OpImplyType imply_type, const OpIOType io_type,
                              const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &dtype_format) {
  MS_EXCEPTION_IF_NULL(op_info);
  bool ret = true;
  try {
    std::shared_ptr<OpIOInfo> op_io = std::make_shared<OpIOInfo>();
    MS_EXCEPTION_IF_NULL(op_io);
    op_io->set_index(obj.at(kIndex));
    op_io->set_name(obj.at(kName));
    if (!dtype_format.empty()) {
      if (!DecodeDtypeFormat(dtype_format, op_io, op_info->inputs_ptr().size() + op_info->outputs_ptr().size())) {
        MS_LOG(ERROR) << "Decode dtype format failed";
        return false;
      }
    } else {
      op_io->set_dtypes(obj.at(kDtype));
      op_io->set_formats(obj.at(kFormat));
    }
    if (op_io->dtypes().size() != op_io->formats().size()) {
      MS_LOG(ERROR) << "op " << op_io->name() << " dtype size: " << op_io->dtypes()
                    << " is not equal to format size: " << op_io->formats();
      return false;
    }
    if (obj.find(kParamType) != obj.end()) {
      op_io->set_param_type(obj.at(kParamType));
    }
    if (imply_type == kTBE) {
      if (obj.find(kNeedCompile) != obj.end()) {
        op_io->set_need_compile(obj.at(kNeedCompile));
      }
      if (obj.find(kShape) != obj.end()) {
        op_io->set_shape(obj.at(kShape));
      }
      if (obj.find(kReshapeType) != obj.end()) {
        op_io->set_reshape_type(obj.at(kReshapeType));
      }
      if (obj.find(kValueDepend) != obj.end()) {
        op_io->set_value_depend(obj.at(kValueDepend));
      }
    }

    if (io_type == kInput) {
      op_info->add_inputs_ptr(op_io);
    } else if (io_type == kOutput) {
      op_info->add_outputs_ptr(op_io);
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "DecodeInputOutput failed" << e.what();
    ret = false;
  }
  return ret;
}

std::shared_ptr<OpInfo> OpLib::FindOp(const std::string &op_name, OpImplyType imply_type, bool is_dynamic_shape) {
  if (!OpLib::RegOpFromLocalInfo()) {
    MS_LOG(INFO) << "Warning reg local op info failed.";
  }
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  bool is_gpu = (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kGPUDevice);
  if (is_gpu && (imply_type == kTBE || imply_type == kAICPU)) {
    MS_LOG(ERROR) << "FindOp failed: opname: " << op_name << ", imply_type: " << ImplTypeToStr(imply_type)
                  << ", current op num: " << op_info_.size();
    return nullptr;
  }
  std::string target_processor = is_gpu ? kCUDA : kAiCore;
  std::string op_name_transform(op_name);
  if (imply_type == kTBE && front_tbe_transform.find(op_name) != front_tbe_transform.end()) {
    op_name_transform = front_tbe_transform.at(op_name);
  } else if (imply_type == kTBE && front_tbe_transform_dynamic.find(op_name) != front_tbe_transform_dynamic.end()) {
    if (is_dynamic_shape) {
      op_name_transform = front_tbe_transform_dynamic.at(op_name).at(1);
    } else {
      op_name_transform = front_tbe_transform_dynamic.at(op_name).at(0);
    }
  }
  for (auto [iter, end] = op_info_.equal_range(op_name_transform); iter != end; ++iter) {
    auto &op_info = (*iter).second;
    MS_EXCEPTION_IF_NULL(op_info);
    if (op_info->imply_type() != imply_type) {
      continue;
    }
    if (imply_type == kAKG && op_info->processor() != target_processor) {
      continue;
    }
    if (is_dynamic_shape && !op_info->dynamic_shape()) {
      continue;
    }
    return op_info;
  }
  MS_LOG(INFO) << "FindOp failed: opname: " << op_name_transform << ", imply_type: " << ImplTypeToStr(imply_type)
               << ", current op num: " << op_info_.size() << " is_dynamic_shape:" << is_dynamic_shape;
  return nullptr;
}

bool OpLib::GetRefInfo(const std::shared_ptr<OpInfo> &op_info) {
  MS_EXCEPTION_IF_NULL(op_info);
  const auto &output_infos = op_info->outputs_ptr();
  const auto &input_infos = op_info->inputs_ptr();
  for (size_t out_index = 0; out_index < output_infos.size(); out_index++) {
    MS_EXCEPTION_IF_NULL(output_infos[out_index]);
    const auto &out_name = output_infos[out_index]->name();
    for (size_t in_index = 0; in_index < input_infos.size(); in_index++) {
      MS_EXCEPTION_IF_NULL(input_infos[in_index]);
      const auto &in_name = input_infos[in_index]->name();
      if (out_name == in_name) {
        if (op_info->has_ref_index(out_index)) {
          MS_LOG(ERROR) << "The out_index " << out_index << " is already in ref_info";
          return false;
        }
        op_info->add_ref_pair(out_index, in_index);
      }
    }
  }
  return true;
}

bool OpLib::CheckRepetition(const std::shared_ptr<OpInfo> &op_info) {
  MS_EXCEPTION_IF_NULL(op_info);
  for (auto [iter, end] = op_info_.equal_range(op_info->op_name()); iter != end; ++iter) {
    auto &exist_op_info = (*iter).second;
    MS_EXCEPTION_IF_NULL(exist_op_info);
    if (exist_op_info->equals_to(op_info)) {
      return true;
    }
  }
  return false;
}
}  // namespace kernel
}  // namespace mindspore
