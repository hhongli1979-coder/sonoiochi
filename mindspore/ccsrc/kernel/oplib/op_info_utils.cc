/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "kernel/oplib/op_info_utils.h"

#include <fstream>
#include <algorithm>
#include <map>
#include <set>
#include <vector>
#include <string>
#include <memory>
#include <nlohmann/json.hpp>
#include "kernel/oplib/op_info_keys.h"
#include "kernel/oplib/op_info_constants.h"
#include "kernel/oplib/super_bar.h"
#include "kernel/oplib/oplib.h"
namespace mindspore::kernel {
constexpr auto kVersion910A = "Ascend910A";
constexpr auto kVersion910B = "Ascend910B4";
constexpr auto kVersion910APath =
  "/usr/local/Ascend/latest/opp/op_impl/built-in/ai_core/tbe/config/ascend910/aic-ascend910-ops-info.json";
constexpr auto kVersion910BPath =
  "/usr/local/Ascend/latest/opp/op_impl/built-in/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json";
const std::map<std::string, std::string> kVersionPathMap = {{kVersion910A, kVersion910APath},
                                                            {kVersion910B, kVersion910BPath}};
const std::map<std::string, OpPattern> kPatternMap = {
  {kFormatAgnostic, kFormatAgnosticPattern},
  {kBroadcast, kBroadcastPattern},
  {kReduce, kReducePattern},
};

#define MAKE_SHARE_CHECK(expr1)                                 \
  try {                                                         \
    expr1;                                                      \
  } catch (std::exception & e) {                                \
    MS_LOG(EXCEPTION) << "Make share ptr failed: " << e.what(); \
  }

bool OpInfoUtils::GenerateOpInfos(const std::string &version) {
  // Step1: Load json file
  nlohmann::json js;
  if (!LoadOpInfoJson(version, &js)) {
    MS_LOG(ERROR) << "Load op info json failed, version: " << version;
    return false;
  }
  std::multimap<std::string, OpInfoPtr> op_infos;
  for (auto item = js.begin(); item != js.end(); ++item) {
    const std::string &op_type = item.key();
    // hard code
    if (SuperBar::IsSkipNode(op_type)) {
      MS_LOG(WARNING) << "Skip node: " << op_type;
      continue;
    }
    // Step2. Parse common item
    OpInfoPtr op_info_ptr = nullptr;
    MAKE_SHARE_CHECK(op_info_ptr = std::make_shared<OpInfo>())
    op_info_ptr->set_op_name(op_type);
    op_info_ptr->set_imply_type(kImplyTBE);
    try {
      if (!ParseCommonItem(*item, op_info_ptr)) {
        MS_LOG(ERROR) << "Parse common item failed, js: " << item->dump() << ", op_type" << op_type;
        return false;
      }
      // Step3. Parse op attr
      if (!ParseAttrs(*item, op_info_ptr)) {
        MS_LOG(ERROR) << "Parse attr failed, js: " << item->dump() << ", op_type" << op_type;
        return false;
      }
      // Step4. Parse op io info
      if (!ParseOpIOInfo(*item, op_info_ptr)) {
        MS_LOG(ERROR) << "Parse op info failed, js: " << item->dump() << ", op_type" << op_type;
        return false;
      }
      // Step5: Set kernel name
      SetKernelName(op_info_ptr);
    } catch (std::exception &e) {
      MS_LOG(ERROR) << "Parse op info failed. node: " << op_type << " , json info: " << item->dump() << ", because of "
                    << e.what();
      return false;
    }
    op_infos.emplace(op_type, op_info_ptr);
  }

  OpLib::op_info_[kImplyTBE].insert(op_infos.begin(), op_infos.end());
  return true;
}

bool OpInfoUtils::LoadOpInfoJson(const std::string &version, nlohmann::json *js_) {
  std::string dir = common::GetEnv("MINDSPORE_OP_INFO_JSON_PATH");
  if (dir.empty()) {
    auto iter = kVersionPathMap.find(version);
    if (iter != kVersionPathMap.end()) {
      dir = iter->second;
    } else {
      MS_LOG(ERROR) << "Can not find the json config, version: " << version;
      return false;
    }
  }

  if (dir.size() >= PATH_MAX) {
    MS_LOG(ERROR)
      << "Invalid environment variable 'MINDSPORE_OP_INFO_JSON_PATH', the path length should be smaller than "
      << PATH_MAX << ", but got " << dir;
    return false;
  }
  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, common::SafeCStr(dir), PATH_MAX) == nullptr) {
    MS_LOG(ERROR) << "Op info path is invalid: " << dir;
    return false;
  }
#else
  if (realpath(common::SafeCStr(dir), real_path) == nullptr) {
    MS_LOG(ERROR) << "Invalid environment variable 'MINDSPORE_OP_INFO_JSON_PATH', the path is: " << dir
                  << ". Please check (1) whether the path exists, (2) whether the path has the access permission, "
                  << "(3) whether the path is too long. ";
    return false;
  }
#endif
  if (strlen(real_path) >= PATH_MAX) {
    MS_LOG(ERROR) << "Invalid environment variable 'MINDSPORE_OP_INFO_PATH', the absolute path length should be smaller"
                  << " than " << PATH_MAX << ", but got " << real_path;
    return false;
  }

  std::ifstream file(real_path);
  if (!file.is_open()) {
    MS_LOG(ERROR) << "Open op info file failed, real_path: " << real_path;
    return false;
  }
  file >> (*js_);
  file.close();
  return true;
}

namespace {
#define CHECK_VALUE(json, value)              \
  if ((json).find((value)) == (json).end()) { \
    return false;                             \
  }

bool GetJsonValue(const nlohmann::json &item, const std::string &key, std::string *value) {
  if (item.find(key) == item.end()) {
    MS_LOG(WARNING) << "Get value failed, item: " << item.dump() << ", key: " << key;
    return false;
  }
  *value = item.at(key);
  return true;
}

bool GetJsonSubItem(const nlohmann::json &item, const std::string &key, nlohmann::json *ret) {
  auto iter = item.find(key);
  if (iter == item.end()) {
    return false;
  }
  *ret = *iter;
  return true;
}

// hard code
std::string GetFormat(const std::string &format) {
  const std::map<std::string, std::string> format_maps = {
    {kOpFormat_NCHW, kOpFormat_DEFAULT}, {kOpFormat_ND, kOpFormat_DEFAULT}, {kOpFormat_FRACTAL_Z, kOpFormat_FRAC_Z}};
  auto iter = format_maps.find(format);
  if (iter != format_maps.end()) {
    return iter->second;
  }
  return format;
}

void SplitToVector(const std::string &s, std::vector<std::string> *v) {
  std::string::size_type pos1 = 0;
  std::string::size_type pos2 = s.find(',');
  while (std::string::npos != pos2) {
    std::string tmp = s.substr(pos1, pos2 - pos1);
    v->push_back(tmp);
    pos1 = pos2 + 1;
    while (s[pos1] == ' ') {
      pos1++;
    }
    pos2 = s.find(',', pos1);
  }
  if (pos1 != s.length()) {
    std::string tmp = s.substr(pos1);
    v->push_back(tmp);
  }
}

bool ParseCommonDynamicShapeSupport(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_dynamic_shape_support(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonOp(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kPattern)
  auto iter = kPatternMap.find(item.at(kPattern));
  auto pattern = iter != kPatternMap.end() ? iter->second : kCommonPattern;
  op_info_ptr->set_op_pattern(pattern);
  return true;
}

bool ParseCommonSlicePattern(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kValue)
  std::string slice_pattern_str = item.at(kValue);
  SlicePattern slice_pattern = PATTERN_RESERVED;
  auto iter = kSlicePatternMap.find(slice_pattern_str);
  if (iter != kSlicePatternMap.end()) {
    slice_pattern = iter->second;
  }
  op_info_ptr->set_slice_pattern(slice_pattern);
  return true;
}
bool ParseCommonNeedCheckSupport(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_need_check_supported(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonRangeLimit(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kValue)
  op_info_ptr->set_range_limit(item.at(kValue));
  return true;
}

bool ParseCommonSgatKeyAttr(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kList)
  std::string attr = item.at(kList);
  std::vector<std::string> sgat_key_attrs = {};
  SplitToVector(attr, &sgat_key_attrs);
  op_info_ptr->set_sagt_key_attrs(sgat_key_attrs);
  return true;
}

bool ParseCommonOpFile(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kValue)
  op_info_ptr->set_op_file(item.at(kValue));
  return true;
}

bool ParseCommonOpInterface(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kValue)
  op_info_ptr->set_op_interface(item.at(kValue));
  return true;
}

bool ParseCommonBinfile(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kName)
  op_info_ptr->set_binfile(item.at(kName));
  return true;
}

bool ParseCommonKernel(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kName)
  op_info_ptr->set_kernel_name(item.at(kName));
  return true;
}

bool ParseCommonAsync(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_async_flag(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonCompute(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kCost)
  std::string value = item.at(kCost);
  op_info_ptr->set_compute_cost(atoi(value.c_str()));
  return true;
}

bool ParseCommonDynamicFormat(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_is_dynamic_format(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonPartial(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_partial_flag(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonPrecisionReduce(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_precision_reduce(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonDynamicRankSupport(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_dynamic_rank_support(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonDynamicCompileStatic(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_dynamic_compile_static_(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonHeavyOp(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_heavy_op(item.at(kFlag) == kTrue);
  return true;
}

bool ParseCommonCube(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  CHECK_VALUE(item, kFlag)
  op_info_ptr->set_cube_op(item.at(kFlag) == kTrue);
  return true;
}

std::map<std::string, std::function<bool(const nlohmann::json &item, const OpInfoPtr &op_info_ptr)>>
  parse_common_funcs = {{kDynamicShapeSupport, ParseCommonDynamicShapeSupport},
                        {kOp, ParseCommonOp},
                        {kSlicePattern, ParseCommonSlicePattern},
                        {kNeedCheckSupport, ParseCommonNeedCheckSupport},
                        {kRangeLimit, ParseCommonRangeLimit},
                        {kGgatKeyAttr, ParseCommonSgatKeyAttr},
                        {kOpFile, ParseCommonOpFile},
                        {kOpInterface, ParseCommonOpInterface},
                        {kBinfile, ParseCommonBinfile},
                        {kKernel, ParseCommonKernel},
                        {kAsync, ParseCommonAsync},
                        {kCompute, ParseCommonCompute},
                        {kDynamicFormat, ParseCommonDynamicFormat},
                        {kPartial, ParseCommonPartial},
                        {kPrecisionReduce, ParseCommonPrecisionReduce},
                        {kDynamincRankSupport, ParseCommonDynamicRankSupport},
                        {kDynamicCompileStatic, ParseCommonDynamicCompileStatic},
                        {kHeavyOp, ParseCommonHeavyOp},
                        {kCubeOp, ParseCommonCube}};

bool ParseAttrParamType(const std::string &value, const OpAttrPtr &op_attr_ptr) {
  op_attr_ptr->set_param_type(value);
  return true;
}

bool ParseAttrType(const std::string &value, const OpAttrPtr &op_attr_ptr) {
  op_attr_ptr->set_type(value);
  return true;
}

bool ParseAttrDefaultValue(const std::string &value, const OpAttrPtr &op_attr_ptr) {
  std::string res = value;
  auto pos = value.find('[');
  if (pos != std::string::npos) {
    const size_t remove_len = 2;
    res = value.substr(1, value.length() - remove_len);
  }
  op_attr_ptr->set_default_value(res);
  return true;
}

bool ParseAttrValue(const std::string &value, const OpAttrPtr &op_attr_ptr) {
  op_attr_ptr->set_value(value);
  return true;
}

std::map<std::string, std::function<bool(const std::string &value, const OpAttrPtr &op_attr_ptr)>> parse_attr_funcs = {
  {kParamType, ParseAttrParamType},
  {kType, ParseAttrType},
  {kDefaultValue, ParseAttrDefaultValue},
  {kValue, ParseAttrValue}};

bool ParseIODtype(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  std::vector<std::string> dtypes = {};
  SplitToVector(value, &dtypes);
  op_io_info_ptr->set_dtypes(dtypes);
  return true;
}

bool ParseIOFormat(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  std::vector<std::string> formats = {};
  SplitToVector(value, &formats);
  (void)std::transform(formats.begin(), formats.end(), formats.begin(),
                       [](const auto &item) { return GetFormat(item); });
  op_io_info_ptr->set_formats(formats);
  return true;
}

bool ParseIOName(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_name(value);
  return true;
}

bool ParseIOParamType(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_param_type(value);
  return true;
}

bool ParseIOUnKnownShapeFormat(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  std::vector<std::string> formats = {};
  SplitToVector(value, &formats);
  (void)std::transform(formats.begin(), formats.end(), formats.begin(),
                       [](const auto &item) { return GetFormat(item); });
  op_io_info_ptr->set_unknown_shape_formats(formats);
  return true;
}

bool ParseIOReshapeType(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_reshape_type(value);
  return true;
}

bool ParseIOShape(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_shape(value);
  return true;
}

bool ParseIONeedCompile(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_need_compile(value == kTrue);
  return true;
}

bool ParseIOValueDepend(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_value_depend(value);
  return true;
}

bool ParseIOShapesType(const std::string &value, const OpIOInfoPtr &op_io_info_ptr) {
  op_io_info_ptr->set_shapes_type(value);
  return true;
}

std::map<std::string, std::function<bool(const std::string &value, const OpIOInfoPtr &op_io_info_ptr)>>
  parse_io_info_funcs = {{kDtype, ParseIODtype},
                         {kFormat, ParseIOFormat},
                         {kName, ParseIOName},
                         {kParamType, ParseIOParamType},
                         {kUnknowShapeFormat, ParseIOUnKnownShapeFormat},
                         {kReshapeType, ParseIOReshapeType},
                         {kShape, ParseIOShape},
                         {kNeedCompile, ParseIONeedCompile},
                         {kValueDepend, ParseIOValueDepend},
                         {kShapesType, ParseIOShapesType}};
}  // namespace

bool OpInfoUtils::ParseCommonItem(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  for (auto iter = item.begin(); iter != item.end(); ++iter) {
    const std::string &key = iter.key();
    auto func = parse_common_funcs.find(key);
    if (func == parse_common_funcs.end()) {
      if (key.find(kInput) != std::string::npos && key.find(kOutput) != std::string::npos &&
          key.find(kAttr) != std::string::npos) {
        MS_LOG(WARNING) << "Parse common key: " << iter.key() << " not found, json: " << item.dump();
      }
      continue;
    }
    if (!func->second(*iter, op_info_ptr)) {
      MS_LOG(ERROR) << "Parse common failed: " << iter->dump();
      return false;
    }
  }
  return true;
}

bool OpInfoUtils::ParseAttrs(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  nlohmann::json attr;
  if (!GetJsonSubItem(item, kAttr, &attr)) {
    return true;
  }
  std::string attr_name_value;
  if (!GetJsonValue(attr, kList, &attr_name_value)) {
    MS_LOG(ERROR) << "Parse attr failed, attr: " << attr.dump();
    return false;
  }
  std::vector<std::string> attr_names = {};
  SplitToVector(attr_name_value, &attr_names);
  std::string attr_name_prefix = "attr_";
  for (auto &name : attr_names) {
    auto attr_name = attr_name_prefix + name;
    nlohmann::json attr_suffix;
    if (!GetJsonSubItem(item, attr_name, &attr_suffix)) {
      MS_LOG(ERROR) << "Parse attr failed, attr: " << attr.dump();
      return false;
    }
    OpAttrPtr op_attr_ptr = nullptr;
    MAKE_SHARE_CHECK(op_attr_ptr = std::make_shared<OpAttr>())
    op_attr_ptr->set_name(name);
    for (auto iter_attr = attr_suffix.begin(); iter_attr != attr_suffix.end(); iter_attr++) {
      auto func = parse_attr_funcs.find(iter_attr.key());
      if (func == parse_attr_funcs.end()) {
        MS_LOG(WARNING) << "Parse attr key: " << iter_attr.key() << " not found, json: " << attr_suffix.dump();
        continue;
      }
      if (!func->second(attr_suffix.at(iter_attr.key()), op_attr_ptr)) {
        MS_LOG(ERROR) << "Parse attr failed, attr: " << attr.dump() << ", item: " << iter_attr->dump();
        return false;
      }
    }
    op_info_ptr->add_attrs_ptr(op_attr_ptr);
  }

  return true;
}

bool OpInfoUtils::ParseOpIOInfo(const nlohmann::json &item, const OpInfoPtr &op_info_ptr) {
  // parse input
  if (!ParseOpIOInfoImpl(item, true, op_info_ptr)) {
    MS_LOG(ERROR) << "Parse input failed, js: " << item.dump();
    return false;
  }
  // parse output
  if (!ParseOpIOInfoImpl(item, false, op_info_ptr)) {
    MS_LOG(ERROR) << "Parse output failed, js: " << item.dump();
    return false;
  }
  // update io format
  UpdateIOFormat(op_info_ptr);
  // Updata input orders
  UpdateInputOrders(op_info_ptr);
  // update ref map
  UpdateRefInfo(op_info_ptr);
  return true;
}

bool OpInfoUtils::ParseOpIOInfoImpl(const nlohmann::json &item, bool is_input, const OpInfoPtr &op_info_ptr) {
  int index = 0;
  std::string prefix = is_input ? kInput : kOutput;
  std::string key = prefix + std::to_string(index);
  nlohmann::json ret;
  // input
  while (GetJsonSubItem(item, key, &ret)) {
    OpIOInfoPtr op_io_info_ptr = nullptr;
    MAKE_SHARE_CHECK(op_io_info_ptr = std::make_shared<OpIOInfo>())
    for (auto iter = ret.begin(); iter != ret.end(); iter++) {
      auto func = parse_io_info_funcs.find(iter.key());
      if (func == parse_io_info_funcs.end()) {
        MS_LOG(WARNING) << "Parse IO key: " << iter.key() << " not found, json: " << ret.dump();
        continue;
      }
      if (!func->second(ret.at(iter.key()), op_io_info_ptr)) {
        MS_LOG(ERROR) << "Parse input/output failed, item: " << iter->dump();
        return false;
      }
    }
    op_io_info_ptr->set_index(index);
    if (is_input) {
      op_info_ptr->add_inputs_ptr(op_io_info_ptr);
    } else {
      op_info_ptr->add_outputs_ptr(op_io_info_ptr);
    }
    key = prefix + std::to_string(++index);
  }
  return true;
}

// Sometimes input/output format only has unknown format, so set format with unknown format, eg: OneHot.
void OpInfoUtils::UpdateIOFormat(const OpInfoPtr &op_info_ptr) {
  auto op_io_info_inputs = op_info_ptr->inputs_ptr();
  for (auto &iter : op_io_info_inputs) {
    if (iter->formats().empty() && !iter->unknown_shape_formats().empty()) {
      iter->set_formats(iter->unknown_shape_formats());
    }
  }
  auto op_io_info_outputs = op_info_ptr->outputs_ptr();
  for (auto &iter : op_io_info_outputs) {
    if (iter->formats().empty() && !iter->unknown_shape_formats().empty()) {
      iter->set_formats(iter->unknown_shape_formats());
    }
  }
}

void OpInfoUtils::UpdateInputOrders(const OpInfoPtr &op_info_ptr) {
  auto op_name = op_info_ptr->op_name();
  auto orders = SuperBar::GetSBNodeInputOrder(op_name);
  if (orders.empty()) {
    return;
  }
  std::vector<std::shared_ptr<OpIOInfo>> tmp = op_info_ptr->inputs_ptr();
  if (tmp.size() != orders.size()) {
    MS_LOG(EXCEPTION) << "Op input size not equal order size, (" << tmp.size() << ", " << orders.size() << ")";
  }
  for (size_t i = 0; i < orders.size(); ++i) {
    tmp[i] = op_info_ptr->inputs_ptr().at(orders[i]);
    tmp[i]->set_index(SizeToInt(i));
  }
  op_info_ptr->set_inputs_ptr(tmp);
}

void OpInfoUtils::UpdateRefInfo(const OpInfoPtr &op_info_ptr) {
  auto op_io_info_inputs = op_info_ptr->inputs_ptr();
  auto op_io_info_outputs = op_info_ptr->outputs_ptr();
  for (const auto &input : op_io_info_inputs) {
    for (const auto &output : op_io_info_outputs) {
      if (input->name() == output->name()) {
        op_info_ptr->add_ref_pair(output->index(), input->index());
      }
    }
  }
}

void OpInfoUtils::SetKernelName(const OpInfoPtr &op_info_ptr) {
  std::string file_name = op_info_ptr->op_file();
  std::string kernel_name = file_name;
  if (file_name.empty()) {
    kernel_name = NormalizeKernelName(op_info_ptr->op_name());
  }
  op_info_ptr->set_kernel_name(kernel_name);
}

std::string OpInfoUtils::NormalizeKernelName(const std::string &op_name) {
  std::string tmp;
  bool head = false;
  for (auto iter = op_name.begin(); iter != op_name.end(); ++iter) {
    if (std::islower(*iter)) {
      head = false;
    }
    if (std::isdigit(*iter)) {
      head = true;
    }
    if (std::isupper(*iter) && iter != op_name.begin()) {
      if (!head) {
        tmp.insert(tmp.end(), '_');
        head = true;
      } else {
        if (iter + 1 != op_name.end()) {
          if (std::islower(*(iter + 1))) {
            tmp.insert(tmp.end(), '_');
          }
        }
      }
    }
    tmp.insert(tmp.end(), *iter);
  }
  std::transform(tmp.begin(), tmp.end(), tmp.begin(), ::tolower);
  return tmp;
}
}  // namespace mindspore::kernel
