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

#include "kernel/oplib/oplib.h"

#include <memory>
#include <map>
#include <fstream>
#include "kernel/oplib/op_info_keys.h"
#include "kernel/oplib/opinfo.h"
#include "utils/log_adapter.h"
#include "utils/overload.h"
#include "utils/ms_context.h"
#include "kernel/oplib/super_bar.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr auto kInputToAttrIndex = "input_to_attr_index";
constexpr auto kRealInputIndex = "real_input_index";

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
}  // namespace

std::map<OpImplyType, std::multimap<std::string, OpInfoPtr>> OpLib::op_info_ = {};

bool OpLib::RegOp(const std::string &json_string, const std::string &impl_path) {
  try {
    auto op_json = nlohmann::json::parse(json_string);
    std::string op_name = op_json.at(kOpName);
    std::string imply_type_string = op_json.at(kImplyType);
    auto iter = kImplyTypeMap.find(imply_type_string);
    if (iter == kImplyTypeMap.end()) {
      MS_LOG(ERROR) << "Not support imply_type: " << imply_type_string;
      return false;
    }
    if (!DecodeOpInfo(op_json, iter->second, impl_path)) {
      MS_LOG(ERROR) << "RegOp failed: op_name: " << op_name << " imply_type " << imply_type_string;
      return false;
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Get op json elements failed: " << e.what();
  }
  return true;
}

bool OpLib::LoadSuperBarConfig(const std::string &suber_bar_config) { return SuperBar::LoadSBConfig(suber_bar_config); }

void OpLib::DecodeTBESpecificInfo(const nlohmann::json &obj, const std::shared_ptr<OpInfo> &op_info) {
  const std::map<std::string, kernel::OpPattern> kOpPatternMap = {
    {kFormatAgnostic, kFormatAgnosticPattern}, {kBroadcast, kBroadcastPattern}, {kReduce, kReducePattern}};
  MS_EXCEPTION_IF_NULL(op_info);
  op_info->set_async_flag(obj.at(kAsyncFlag));
  op_info->set_binfile(obj.at(kBinfileName));
  op_info->set_compute_cost(obj.at(kComputeCost));
  op_info->set_kernel_name(obj.at(kKernelNamePy));
  op_info->set_partial_flag(obj.at(kPartialFlag));
  op_info->set_need_check_supported(obj.at(kNeedCheckSupported));

  if (obj.find(kDynamicShape) != obj.end()) {
    op_info->set_dynamic_shape_support(obj.at(kDynamicShape));
  }

  if (obj.find(kDynamicCompileStaticPy) != obj.end()) {
    op_info->set_dynamic_compile_static_(obj.at(kDynamicCompileStaticPy));
  }

  if (obj.find(kIsDynamicFormat) != obj.end()) {
    op_info->set_dynamic_format(obj.at(kIsDynamicFormat));
  }

  if (obj.find(kInputToAttrIndex) != obj.end()) {
    op_info->set_input_to_attr_index(obj.at(kInputToAttrIndex));
  }

  if (obj.find(kRealInputIndex) != obj.end()) {
    std::vector<size_t> real_input_index = obj.at(kRealInputIndex);
    std::map<size_t, size_t> real_index;
    std::map<size_t, size_t> ori_index;
    for (size_t i = 0; i < real_input_index.size(); ++i) {
      (void)real_index.emplace(std::pair{i, real_input_index.at(i)});
      (void)ori_index.emplace(std::pair{real_input_index.at(i), i});
    }
    op_info->set_real_input_index(std::pair{real_index, ori_index});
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
    MS_LOG(ERROR) << "Invalid environment variable 'MINDSPORE_OP_INFO_PATH', the path length should be smaller than "
                  << PATH_MAX << ", but got " << dir;
    return false;
  }
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, common::SafeCStr(dir), PATH_MAX) == nullptr) {
    MS_LOG(ERROR) << "Op info path is invalid: " << dir;
    return false;
  }
#else
  if (realpath(common::SafeCStr(dir), real_path) == nullptr) {
    MS_LOG(ERROR) << "Invalid environment variable 'MINDSPORE_OP_INFO_PATH', the path is: " << dir
                  << ". Please check (1) whether the path exists, (2) whether the path has the access permission, "
                  << "(3) whether the path is too long. ";
    return false;
  }
  if (strlen(real_path) >= PATH_MAX) {
    MS_LOG(ERROR) << "Invalid environment variable 'MINDSPORE_OP_INFO_PATH', the absolute path length should be smaller"
                  << " than " << PATH_MAX << ", but got " << real_path;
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

bool OpLib::DecodeOpInfo(const nlohmann::json &obj, const mindspore::kernel::OpImplyType &imply_type,
                         const std::string &impl_path) {
  std::shared_ptr<OpInfo> op_info = std::make_shared<OpInfo>();
  MS_EXCEPTION_IF_NULL(op_info);
  op_info->set_op_name(obj.at(kOpName));
  op_info->set_impl_path(impl_path);
  op_info->set_imply_type(imply_type);
  //  op_info->set_fusion_type(obj.at(kFusionType));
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
    if (!DecodeInputOutput(input, imply_type, true, op_info, dtype_format)) {
      MS_LOG(ERROR) << "DecodeInputOutput Failed";
      return false;
    }
  }
  auto outputs = obj.at(kOutputs);
  for (const auto &output : outputs) {
    if (!DecodeInputOutput(output, imply_type, false, op_info, dtype_format)) {
      MS_LOG(ERROR) << "DecodeInputOutput Failed";
      return false;
    }
  }
  if (CheckRepetition(imply_type, op_info)) {
    MS_LOG(WARNING) << "This op info has been already registered. op name: " << op_info->op_name();
    return true;
  }
  if (!GetRefInfo(op_info)) {
    MS_LOG(ERROR) << "GetRefInfo Failed";
    return false;
  }
  op_info_[imply_type].insert({op_info->op_name(), op_info});
  return true;
}

bool OpLib::DecodeAttr(const nlohmann::json &obj, const OpImplyType &imply_type,
                       const std::shared_ptr<OpInfo> &op_info) {
  MS_EXCEPTION_IF_NULL(op_info);
  bool ret = true;
  try {
    std::shared_ptr<OpAttr> op_attr = std::make_shared<OpAttr>();
    MS_EXCEPTION_IF_NULL(op_attr);
    op_attr->set_name(obj.at(kName));
    if (imply_type != kAICPU) {
      op_attr->set_param_type(obj.at(kParamTypePy));
    }
    op_attr->set_type(obj.at(kType));
    if (imply_type == kTBE) {
      op_attr->set_value(obj.at(kValue));
    }
    if (obj.find(kDefaultValuePy) != obj.end()) {
      op_attr->set_default_value(obj.at(kDefaultValuePy));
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

bool OpLib::DecodeInputOutput(const nlohmann::json &obj, const OpImplyType &imply_type, const OpIOType &io_type,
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
      if (op_info->dynamic_shape_support()) {
        op_io->set_unknownshape_formats(op_io->formats());
      }
    } else {
      op_io->set_dtypes(obj.at(kDtype));
      op_io->set_formats(obj.at(kFormat));
      if (op_info->dynamic_shape_support()) {
        op_io->set_unknownshape_formats(obj.at(kFormat));
      }
    }
    if (op_io->dtypes().size() != op_io->formats().size()) {
      MS_LOG(ERROR) << "op " << op_io->name() << " dtype size: " << op_io->dtypes()
                    << " is not equal to format size: " << op_io->formats();
      return false;
    }
    if (obj.find(kParamTypePy) != obj.end()) {
      op_io->set_param_type(obj.at(kParamTypePy));
    }
    if (imply_type == kTBE) {
      if (obj.find(kNeedCompilePy) != obj.end()) {
        op_io->set_need_compile(obj.at(kNeedCompilePy));
      }
      if (obj.find(kShape) != obj.end()) {
        op_io->set_shape(obj.at(kShape));
      }
      if (obj.find(kReshapeTypePy) != obj.end()) {
        op_io->set_reshape_type(obj.at(kReshapeTypePy));
      }
      if (obj.find(kValueDependPy) != obj.end()) {
        op_io->set_value_depend(obj.at(kValueDependPy));
      }
    }

    if (is_input) {
      op_info->add_inputs_ptr(op_io);
    } else {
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
  auto iter = op_info_.find(imply_type);
  if (iter == op_info_.end()) {
    MS_LOG(INFO) << "FindOp failed: opname: " << op_name << ", imply_type: " << imply_type
                 << ", current imply type num: " << op_info_.size() << " is_dynamic_shape:" << is_dynamic_shape;
    return nullptr;
  }
  std::string sb_node_name = op_name;
  if (imply_type == kTBE) {
    sb_node_name = SuperBar::GetSBNodeType(op_name, is_dynamic_shape);
  }
  auto begin = iter->second.lower_bound(sb_node_name);
  auto end = iter->second.upper_bound(sb_node_name);
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  bool is_gpu = (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kGPUDevice);
  bool is_cpu = (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kCPUDevice);
  if (is_gpu && (imply_type == kTBE || imply_type == kAICPU)) {
    MS_LOG(INFO) << "FindOp failed: opname: " << op_name << ", imply_type: " << ImplTypeToStr(imply_type)
                 << ", current op num: " << op_info_.size();
    return nullptr;
  }
  std::string processor = is_gpu ? kCUDA : (is_cpu ? kCpu : kAiCore);
  std::vector<std::shared_ptr<OpInfo>> op_info_list;
  while (begin != end) {
    if (begin->second->op_name() != sb_node_name) {
      continue;
    }
    if (imply_type == kAKG) {
      if (begin->second->processor() == processor) {
        return begin->second;
      }
      ++begin;
      continue;
    }
    auto op_info = begin->second;
    // if not dynamic shape, get opinfo immediately
    if (!is_dynamic_shape) {
      MS_LOG(DEBUG) << "Find static opinfo " << op_name;
      return op_info;
    }
    if (imply_type == kTBE) {
      op_info = std::make_shared<OpInfo>(*begin->second);
      MS_EXCEPTION_IF_NULL(op_info);
      for (const auto &iter_input : op_info->inputs_ptr()) {
        iter_input->set_formats(iter_input->unknowshape_formats());
      }
      for (const auto &iter_output : op_info->outputs_ptr()) {
        iter_output->set_formats(iter_output->unknowshape_formats());
      }
    }
    // The dynamic shape operator is preferred
    if (op_info->dynamic_shape()) {
      MS_LOG(DEBUG) << "Find dynamic opinfo " << op_name;
      return op_info;
    }
    (void)op_info_list.emplace_back(op_info);
    ++begin;
  }
  // If is_dynamic_shape is true, but op_info have no dynamic shape, use first opinfo
  if (!op_info_list.empty()) {
    MS_LOG(DEBUG) << op_name << " get op info size " << op_info_list.size() << ", select first opinfo";
    return op_info_list.front();
  }
  MS_LOG(INFO) << "FindOp failed: opname: " << sb_node_name << ", imply_type: " << imply_type
               << ", current op num: " << iter->second.size() << " is_dynamic_shape:" << is_dynamic_shape;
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

bool OpLib::CheckRepetition(OpImplyType imply_type, const std::shared_ptr<OpInfo> &op_info) {
  MS_EXCEPTION_IF_NULL(op_info);
  auto iter = op_info_.find(imply_type);
  if (iter == op_info_.end()) {
    return false;
  }
  auto begin = iter->second.lower_bound(op_info->op_name());
  auto end = iter->second.upper_bound(op_info->op_name());
  while (begin != end) {
    if (begin->second->equals_to(op_info) && !begin->second->impl_path().empty()) {
      return true;
    }
    ++begin;
  }
  return false;
}
}  // namespace kernel
}  // namespace mindspore
