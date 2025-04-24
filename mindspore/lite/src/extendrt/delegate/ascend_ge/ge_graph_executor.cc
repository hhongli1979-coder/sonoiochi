/**
 * Copyright 2022-2024 Huawei Technologies Co., Ltd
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

#include "extendrt/delegate/ascend_ge/ge_graph_executor.h"
#include <tuple>
#include <algorithm>
#include <utility>
#include <unordered_map>
#include "extendrt/delegate/factory.h"
#include "backend/ge_backend/graph_ir/utils.h"
#include "src/common/common.h"
#include "src/common/file_utils.h"
#include "utils/ms_utils_secure.h"
#include "tools/common/graph_util.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/optimizer/graph/remove_load_pass.h"
#include "src/extendrt/utils/func_graph_utils.h"
#include "flow_graph/data_flow.h"
#ifdef MSLITE_ENABLE_GRAPH_KERNEL
#include "tools/graph_kernel/converter/graph_kernel_optimization.h"
#endif
#include "src/extendrt/utils/tensor_utils.h"
#include "external/ge_common/ge_api_error_codes.h"
#include "src/extendrt/delegate/ascend_ge/aoe_api_tune_process.h"
#include "extendrt/delegate/ascend_ge/ge_utils.h"
#include "extendrt/delegate/ascend_ge/ge_dynamic_utils.h"
#include "extendrt/delegate/ascend_ge/ge_session_manager.h"
#include "mindspore/lite/src/extendrt/cxx_api/file_utils.h"
#include "mindspore/lite/tools/common/custom_ascend_utils.h"
#include "op_proto/inc/array_ops.h"
#include "op_proto/inc/elewise_calculation_ops.h"
#include "mindspore/lite/tools/optimizer/graph/attr_to_args_pass.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_p.h"

namespace mindspore {
namespace {
constexpr auto kProviderGe = "ge";
constexpr auto kDump = "dump";
constexpr auto kDumpMode = "dump_mode";
constexpr auto kProfiling = "profiler";
constexpr auto kDataFlowGraphType = "data_flow";
constexpr auto kCustomInputSize = 2;
constexpr auto kGraphKernelParam = "graph_kernel_param";
constexpr auto kRefModeNone = "none";
constexpr auto kRefModeVariable = "variable";
constexpr auto kRefModeAll = "all";
constexpr float kNumMicrosecondToMillisecond = 1000.0;

#ifdef MSLITE_ENABLE_GRAPH_KERNEL
std::shared_ptr<ConverterPara> ParseGraphKernelConfigs(const ConfigInfos &maps) {
  if (maps.find(kGraphKernelParam) == maps.end()) {
    return nullptr;
  }
  auto param = std::make_shared<ConverterPara>();
  const auto &gk_map = maps.at(kGraphKernelParam);
  std::stringstream oss;
  for (const auto &item : gk_map) {
    oss << "--" << item.first << "=" << item.second << " ";
  }
  param->device = GetSocVersion();
  param->graphKernelParam.graph_kernel_flags = oss.str();
  return param;
}
#endif

backend::ge_backend::DfGraphPtr GenExampleGraph(const std::string &name) {
  MS_LOG(INFO) << "Gen fake graph name is " << name;
  auto graph = std::make_shared<backend::ge_backend::DfGraph>(name);
  auto shape_data = std::vector<int64_t>({1, 1, 1, 1});
  backend::ge_backend::GeTensorDesc desc_data(ge::Shape(shape_data), ge::FORMAT_ND, ge::DT_FLOAT16);
  auto data = ge::op::Data("data");
  data.set_attr_index(0);
  data.update_input_desc_x(desc_data);
  data.update_output_desc_y(desc_data);
  auto add = ge::op::Add("add").set_input_x1(data).set_input_x2(data);
  std::vector<backend::ge_backend::Operator> inputs{data};
  std::vector<backend::ge_backend::Operator> outputs{add};
  graph->SetInputs(inputs);
  graph->SetOutputs(outputs);
  return graph;
}

bool UpdateOmCacheIdxFile(const std::string &idx_file_name) {
  std::ifstream ifs(idx_file_name);
  if (!ifs.good() || !ifs.is_open()) {
    MS_LOG(INFO) << "model cache idx json not exists, idx file: " << idx_file_name << ", skip create small ge graph";
    return false;
  }
  nlohmann::json dump_cfg_json;
  try {
    dump_cfg_json = nlohmann::json::parse(ifs);
    const std::string cache_file_list = "cache_file_list";
    const std::string var_desc_file_name = "var_desc_file_name";
    auto &cache_file_config = dump_cfg_json[cache_file_list];
    if (cache_file_config == nullptr || cache_file_config[0] == nullptr) {
      MS_LOG(WARNING) << "model cache idx json content invalid, idx file: " << idx_file_name
                      << ", skip create small ge graph";
      return false;
    }
    auto &config = cache_file_config[0];
    if (config[var_desc_file_name] != nullptr) {
      config.erase(var_desc_file_name);
      auto new_json_str = dump_cfg_json.dump(4);
      ifs.close();
      std::ofstream ofs(idx_file_name, std::ios::out);
      if (!ofs.is_open()) {
        MS_LOG(WARNING) << "Failed to open model cache idx file for write, idx file: " << idx_file_name
                        << ", skip create small ge graph";
        return false;
      }
      ofs << new_json_str;
      ofs.close();
#ifndef _MSC_VER
      chmod(idx_file_name.c_str(), S_IRUSR);
#endif
      MS_LOG(INFO) << "Erase option " << var_desc_file_name;
    }
    return true;
  } catch (const std::exception &error) {
    MS_LOG(WARNING) << "parse model cache idx json failed, idx file: " << idx_file_name
                    << ", skip create small ge graph";
    return false;
  }
}
}  // namespace

std::atomic_uint32_t GeGraphExecutor::global_graph_idx_ = 0;
uint32_t GeGraphExecutor::GetNextGraphIdx() { return global_graph_idx_++; }
backend::ge_backend::DfGraphPtr GetDataFlowGraph(const FuncGraphPtr &anf_graph,
                                                 const std::map<std::string, std::string> &ge_options) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  auto return_node = anf_graph->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  auto nodes = anf_graph->TopoSort(return_node);
  auto itr = std::find_if(nodes.begin(), nodes.end(), [&](const AnfNodePtr &node) {
    return node != nullptr && node->isa<CNode>() && opt::CheckPrimitiveType(node, prim::kPrimCustom);
  });
  if (itr == nodes.end()) {
    MS_LOG(ERROR) << "The dataflow graph is invalid.";
    return nullptr;
  }
  auto custom_cnode = (*itr)->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(custom_cnode);
  if (custom_cnode->size() != kCustomInputSize) {
    MS_LOG(ERROR) << "The input of dataflow custom node is not 2.";
    return nullptr;
  }
  auto tensor = FuncGraphUtils::GetConstNodeValue(custom_cnode->input(1));
  MS_EXCEPTION_IF_NULL(tensor);
  auto data = tensor->data_c();
  MS_EXCEPTION_IF_NULL(data);
  auto flow_graph = reinterpret_cast<ge::dflow::FlowGraph *>(data);
  MS_EXCEPTION_IF_NULL(flow_graph);
  auto df_graph = std::make_shared<backend::ge_backend::DfGraph>(flow_graph->ToGeGraph());
  return df_graph;
}

GeGraphExecutor::~GeGraphExecutor() {
  if (ge_session_) {
    for (auto graph_id : init_graph_id_list_) {
      ge_session_->RemoveGraph(graph_id);
    }
    for (auto graph_id : compute_graph_id_list_) {
      ge_session_->RemoveGraph(graph_id);
      auto session_context = GeSessionManager::GetGeSessionContext(session_id_);
      if (session_context != nullptr) {
        (void)session_context->feature_graph_ids.erase(graph_id);
      }
    }
    ge_session_ = nullptr;
    GeSessionManager::TryReleaseGeSessionContext(session_id_);
    enable_update_weight_ = false;
    update_weight_ptr_ = nullptr;
  }
}

bool GeGraphExecutor::Init() {
  ge_global_context_ = GeDeviceContext::InitGlobalContext(context_, config_infos_);
  if (ge_global_context_ == nullptr) {
    MS_LOG(ERROR) << "Failed to Init global context";
    return false;
  }
  if (!InitRefModeConfig(config_infos_)) {
    return false;
  }
  std::string model_cache_mode;
  (void)GetConfigOption(lite::kAscendContextSection, lite::kModelCacheMode, &model_cache_mode, config_infos_);
  if (!model_cache_mode.empty()) {
    cache_mode_ = model_cache_mode;
    MS_LOG(INFO) << "Set set model cache mode " << model_cache_mode;
  }
  std::string variable_weights_list;
  (void)GetConfigOption(lite::kAscendContextSection, "variable_weights_list", &variable_weights_list, config_infos_);
  if (!variable_weights_list.empty()) {
    update_weight_ptr_ = std::make_shared<UpdateWeight>();
    if (update_weight_ptr_ == nullptr) {
      MS_LOG(ERROR) << "init update weight ptr failed.";
      return false;
    }
    if (!update_weight_ptr_->ParseUpdateWeightConfig(variable_weights_list)) {
      MS_LOG(ERROR) << "ParseUpdateWeightConfig failed.";
      update_weight_ptr_ = nullptr;
      return false;
    }
    enable_update_weight_ = true;
  }
  return true;
}

bool GeGraphExecutor::InitRefModeConfig(const ConfigInfos &config_infos) {
  std::string ref_mode;
  (void)GetConfigOption(lite::kAscendContextSection, lite::kParameterAsRefData, &ref_mode, config_infos);
  if (!ref_mode.empty()) {
    ref_mode = lite::StringTolower(ref_mode);
    if (ref_mode != kRefModeNone && ref_mode != kRefModeVariable && ref_mode != kRefModeAll) {
      MS_LOG(ERROR) << "Only " << kRefModeNone << ", " << kRefModeVariable << " or " << kRefModeAll
                    << " is supported for " << lite::kParameterAsRefData << ", but got " << ref_mode;
      return false;
    }
    if (ref_mode == kRefModeAll) {
      ref_mode_flag_ = backend::ge_backend::RefModeFlag::kRefModeAll;
    } else if (ref_mode == kRefModeVariable) {
      ref_mode_flag_ = backend::ge_backend::RefModeFlag::kRefModeVariable;
    } else {
      ref_mode_flag_ = backend::ge_backend::RefModeFlag::kRefModeNone;
    }
    MS_LOG(INFO) << "Set parameter ref mode " << ref_mode;
  } else {
    ref_mode_flag_ = backend::ge_backend::RefModeFlag::kRefModeNone;
  }
  return true;
}

void GeGraphExecutor::GetGeSessionOptions(std::map<std::string, std::string> *ge_options_ptr) {
  MS_EXCEPTION_IF_NULL(ge_options_ptr);
  auto &ge_options = *ge_options_ptr;
  ge_options["ge.trainFlag"] = "0";
  ge_options["ge.enablePrintOpPass"] = "0";
  ge_options["ge.exec.device_id"] = std::to_string(device_id_);
  ge_options["ge.exec.staticMemoryPolicy"] = "2";
  if (ref_mode_flag_ != backend::ge_backend::RefModeFlag::kRefModeNone) {
    ge_options["ge.constLifecycle"] = "graph";
  }
  auto config_it = config_infos_.find(lite::kGeSessionOptionsSection);
  if (config_it != config_infos_.end()) {
    for (auto &item : config_it->second) {
      ge_options[item.first] = item.second;
      MS_LOG(INFO) << "Set ge session option " << item.first << " to " << item.second;
    }
  }
  config_it = config_infos_.find(lite::kAscendContextSection);
  if (config_it != config_infos_.end()) {
    GetGeSessionOptionsFromAscendContext(config_it->second, ge_options_ptr);
  }
}

bool GeGraphExecutor::SetModelCacheDir(std::map<std::string, std::string> *session_options_ptr) {
  MS_CHECK_TRUE_RET(session_options_ptr != nullptr, false);
  auto &ge_options = *session_options_ptr;
  auto build_cache_dir = "model_build_cache_" + std::to_string(GetRankID(context_));
  if (lite::CreateDir(build_cache_dir) != RET_OK) {
    MS_LOG(ERROR) << "Failed to create build cache dir " << build_cache_dir;
    return false;
  }
  ge_options[kGeGraphCompilerCacheDir] = build_cache_dir;
  MS_LOG(INFO) << "Update session attr " << kGeGraphCompilerCacheDir << " to " << build_cache_dir;
  return true;
}

bool GeGraphExecutor::SetOfflineBuildModelCacheDir(std::map<std::string, std::string> *session_options_ptr) {
  MS_CHECK_TRUE_RET(session_options_ptr != nullptr, false);
  std::string build_cache_dir;
  auto &ge_options = *session_options_ptr;
  bool build_cache_enabled = false;
  std::string output_file;
  (void)GetConfigOption(lite::kConverterParams, lite::kConverterOutputFile, &output_file, config_infos_);
  std::string output_dir = "./";
  if (output_file.find('/') != std::string::npos) {
    output_dir = output_file.substr(0, output_file.rfind('/') + 1);
  }
  session_id_ = GetSessionId();
  auto ge_session_context = GeSessionManager::GetGeSessionContext(session_id_);
  if (ge_session_context) {
    const auto &last_ge_options = ge_session_context->session_options;
    if (auto it = last_ge_options.find(kGeGraphCompilerCacheDir); it != last_ge_options.end()) {
      build_cache_dir = it->second;
      build_cache_enabled = true;
    }
  }
  if (!build_cache_enabled) {
    std::string mindir_postfix = ".mindir";
    auto ops = output_file.find(mindir_postfix);
    if (ops != std::string::npos && ops == output_file.size() - mindir_postfix.size()) {
      output_file = output_file.substr(0, output_file.size() - mindir_postfix.size());
    }
    if (output_file.empty()) {
      MS_LOG(ERROR) << "Converter output file cannot be empty";
      return false;
    }
    build_cache_dir = output_file + "_variables";
  }
  if (lite::CreateDir(build_cache_dir) != RET_OK) {
    MS_LOG(ERROR) << "Failed to create build cache dir " << build_cache_dir;
    return false;
  }
  ge_options[kGeGraphCompilerCacheDir] = build_cache_dir;
  MS_LOG(INFO) << "Update session attr " << kGeGraphCompilerCacheDir << " to " << build_cache_dir;
  if (build_cache_dir.find(output_dir) == 0) {
    build_cache_relative_dir_ = "./" + build_cache_dir.substr(output_dir.size());
  }
  return true;
}

void GeGraphExecutor::GetGeSessionOptionsFromAscendContext(const std::map<std::string, std::string> &config,
                                                           std::map<std::string, std::string> *ge_options_ptr) {
  MS_EXCEPTION_IF_NULL(ge_options_ptr);
  auto &ge_options = *ge_options_ptr;
  auto option_id = config.find(lite::kDumpPathKey);
  if (option_id != config.end()) {
    auto dump_path = option_id->second;
    auto real_path = lite::RealPath(dump_path.c_str());
    std::ifstream ifs(real_path);
    if (!ifs.good() || !ifs.is_open()) {
      MS_LOG(EXCEPTION) << "The dump config file: " << real_path << " is not exit or open failed.";
    }
    nlohmann::json dump_cfg_json;
    try {
      dump_cfg_json = nlohmann::json::parse(ifs);
    } catch (const nlohmann::json::parse_error &error) {
      MS_LOG(EXCEPTION) << "parse json failed, please check the file: " << real_path;
    }
    if (dump_cfg_json[kDump] != nullptr && dump_cfg_json[kDump][kDumpMode] != nullptr) {
      ge_options["ge.exec.enableDump"] = "1";
      ge_options["ge.exec.dumpMode"] = dump_cfg_json[kDump][kDumpMode].get<std::string>();
    }
  }
  option_id = config.find(lite::kProfilingPathKey);
  if (option_id != config.end()) {
    auto profiling_path = option_id->second;
    auto real_path = lite::RealPath(profiling_path.c_str());
    std::ifstream ifs(real_path);
    if (!ifs.good() || !ifs.is_open()) {
      MS_LOG(EXCEPTION) << "The profiling_path config file: " << real_path << " is not exit or open failed.";
    }
    nlohmann::json profiling_cfg_json;
    try {
      profiling_cfg_json = nlohmann::json::parse(ifs);
    } catch (const nlohmann::json::parse_error &error) {
      MS_LOG(EXCEPTION) << "parse json failed, please check the file: " << real_path;
    }
    if (profiling_cfg_json[kProfiling] != nullptr) {
      ge_options["ge.exec.profilingMode"] = "1";
      ge_options["ge.exec.profilingOptions"] = profiling_cfg_json[kProfiling].dump();
    }
  }
  option_id = config.find(lite::kGeVariableMemoryMaxSize);
  if (option_id != config.end()) {
    ge_options["ge.variableMemoryMaxSize"] = option_id->second;
  }
  option_id = config.find(lite::kGeGraphMemoryMaxSize);
  if (option_id != config.end()) {
    ge_options["ge.graphMemoryMaxSize"] = option_id->second;
  }
  option_id = config.find(lite::kGraphCompilerCacheDirKey);
  if (option_id != config.end()) {
    ge_options[kGeGraphCompilerCacheDir] = option_id->second;
  }
}

static inline std::string TransforPrecisionToAcl(const std::string &precision_mode) {
  static const std::unordered_map<std::string, std::string> precision_map = {
    {"enforce_fp32", "force_fp32"},
    {"preferred_fp32", "allow_fp32_to_fp16"},
    {"enforce_fp16", "force_fp16"},
    {"enforce_origin", "must_keep_origin_dtype"},
    {"preferred_optimal", "allow_mix_precision"}};
  return precision_map.find(precision_mode) != precision_map.end() ? precision_map.at(precision_mode) : precision_mode;
}

void GeGraphExecutor::GetGeGraphOptions(const FuncGraphPtr &anf_graph,
                                        std::map<std::string, std::string> *ge_options_ptr) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  MS_EXCEPTION_IF_NULL(ge_options_ptr);
  auto &ge_options = *ge_options_ptr;
  auto ascend_device_info = GeUtils::GetAscendDeviceInfo(context_);
  if (ascend_device_info == nullptr) {
    MS_LOG(EXCEPTION) << "Failed to get graph session options, can not find ascend device context.";
  }
  uint32_t rank_id = ascend_device_info->GetRankID();
  graph_name_ = std::to_string(rank_id) + "_" + std::to_string(global_graph_idx_) + "_" + anf_graph->ToString();
  std::replace_if(
    graph_name_.begin(), graph_name_.end(), [](char c) { return c == '.'; }, '_');
  ge_options[kGeGraphKey] = graph_name_;
  auto config_it = config_infos_.find(lite::kGeGraphOptionsSection);
  if (config_it != config_infos_.end()) {
    for (auto &item : config_it->second) {
      ge_options[item.first] = item.second;
      MS_LOG(INFO) << "Set ge graph option " << item.first << " to " << item.second;
    }
  }

  auto precision_mode = ascend_device_info->GetPrecisionMode();
  if (!precision_mode.empty()) {
    ge_options["ge.exec.precision_mode"] = TransforPrecisionToAcl(precision_mode);
  }
  config_it = config_infos_.find(lite::kAscendContextSection);
  if (config_it == config_infos_.end()) {
    return;
  }
  auto config = config_it->second;
  auto option_id = config.find(lite::kModifyMixList);
  if (option_id != config.end()) {
    ge_options["ge.exec.modify_mixlist"] = option_id->second;
  }
}

int64_t GeGraphExecutor::GetSessionId() {
  std::string inner_group_id;
  (void)GetConfigOption(lite::kLiteInnerGroupSection, lite::kLiteInnerGroupId, &inner_group_id, config_infos_);
  if (inner_group_id.empty()) {
    return kUnkonwnSessionId;
  }
  int64_t session_id = kUnkonwnSessionId;
  if (!lite::ConvertStrToInt(inner_group_id, &session_id)) {
    MS_LOG(WARNING) << "Failed to parse session_id " << inner_group_id << " to int64_t";
    return kUnkonwnSessionId;
  }
  return session_id;
}

bool GeGraphExecutor::CreateSession(const std::map<std::string, std::string> &extra_options) {
  if (ge_session_ != nullptr) {
    MS_LOG(INFO) << "Ge session has already been created";
    return true;
  }
  session_id_ = GetSessionId();
  device_id_ = GetDeviceID(context_);
  (void)setenv("GE_TRAIN", "0", 1);
  std::map<std::string, std::string> session_options = extra_options;
  GetGeSessionOptions(&session_options);
  auto option_id = session_options.find(kGeGraphCompilerCacheDir);
  if (option_id != session_options.end()) {
    build_cache_dir_ = option_id->second;
  }
  session_options_ = session_options;
  ge_session_ = GeSessionManager::CreateGeSession(session_id_, session_options);
  if (ge_session_ == nullptr) {
    MS_LOG(ERROR) << "Failed to create ge session";
    return false;
  }
  return true;
}

bool GeGraphExecutor::AddGraph(const backend::ge_backend::DfGraphPtr &graph,
                               const std::map<std::string, std::string> &options, uint32_t *graph_id_ret) {
  if (ge_session_ == nullptr) {
    MS_LOG(ERROR) << "Failed to add graph, ge session cannot be nullptr";
    return false;
  }
  auto graph_id = GetNextGraphIdx();
  for (auto &option : options) {
    MS_LOG(INFO) << "GE Graph " << graph_id << " option " << option.first << " = " << option.second;
  }
  auto ge_status = ge_session_->AddGraph(static_cast<uint32_t>(graph_id), *(graph), options);
  if (ge_status != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Call GE AddGraph Failed: " << ge::GEGetErrorMsg();
    return false;
  }
  *graph_id_ret = graph_id;
  return true;
}

void GeGraphExecutor::GetParams(const FuncGraphPtr &anf_graph, backend::ge_backend::TensorOrderMap *param_tensors) {
  MS_EXCEPTION_IF_NULL(anf_graph);

  backend::ge_backend::TensorOrderMap res;
  for (auto &anf_node : anf_graph->parameters()) {
    MS_EXCEPTION_IF_NULL(anf_node);
    auto para = anf_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (para->has_default()) {
      auto value = para->default_param();
      MS_EXCEPTION_IF_NULL(value);
      auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
      MS_EXCEPTION_IF_NULL(tensor);
      auto para_name = para->name();
      res.emplace(para_name, tensor);
    }
  }
  if (session_id_ != kUnkonwnSessionId) {
    std::vector<std::string> graph_params;
    std::transform(res.begin(), res.end(), std::back_inserter(graph_params),
                   [](const auto &item) { return item.first; });
    auto new_params_set = GeSessionManager::UpdateSessionVariables(session_id_, graph_params);
    for (auto &item : res) {
      // parameters not in new_params_set has been init by other graph
      if (new_params_set.find(item.first) == new_params_set.end()) {
        item.second->set_init_flag(true);
      }
    }
  }
  *param_tensors = res;
}

bool GeGraphExecutor::UpdateGraphInputs(const FuncGraphPtr &graph) {
  std::string input_shape_str;
  std::vector<GeDynamicShapeInfo> input_shapes;
  if (!GeDynamicUtils::GetGraphInputShapes(context_, config_infos_, &input_shapes, &input_shape_str)) {
    MS_LOG(ERROR) << "Failed to get input shape from AscendDeviceInfo or config file";
    return false;
  }
  if (input_shapes.empty()) {
    MS_LOG(INFO) << "Not found input shape in AscendDeviceInfo or config file";
    return true;
  }
  auto inputs = graph->get_inputs();
  if (inputs.size() != input_shapes.size()) {
    MS_LOG(ERROR) << "FuncGraph input size " << inputs.size() << " != input size " << input_shapes.size()
                  << " in AscendDeviceInfo or config file " << input_shapes.size();
    return false;
  }
  for (size_t i = 0; i < input_shapes.size(); i++) {
    auto node = inputs[i];
    MS_CHECK_TRUE_RET(node != nullptr, false);
    auto input_shape = input_shapes[i];
    auto para = node->cast<ParameterPtr>();
    if (para == nullptr) {
      MS_LOG(ERROR) << "Cast input to Parameter failed";
      return false;
    }
    MS_LOG(INFO) << "Func graph input_" << i << " " << para->name()
                 << ", shape: " << FuncGraphUtils::GetTensorShape({node, 0});

    auto it = std::find_if(input_shapes.begin(), input_shapes.end(),
                           [&para](const auto &item) { return item.name == para->name(); });
    if (it == input_shapes.end()) {
      MS_LOG(ERROR) << "Failed to find input " << para->name() << " in input_shape " << input_shape_str;
      return false;
    }
    auto abstract = para->abstract();
    if (abstract == nullptr) {
      MS_LOG(ERROR) << "Get input abstract failed";
      return false;
    }
    ShapeVector shape;
    std::transform(it->shape.begin(), it->shape.end(), std::back_inserter(shape),
                   [](const auto &dim) { return dim.dim; });
    MS_LOG(INFO) << "Update shape of input_" << i << " " << para->name() << " to " << shape;
    abstract->set_shape(std::make_shared<abstract::Shape>(shape));
  }
  return true;
}

backend::ge_backend::DfGraphPtr GeGraphExecutor::CreateFakeGraph(const std::map<std::string, std::string> &ge_options) {
  if (enable_update_weight_) {
    MS_LOG(INFO) << "Enable update weight, skip create small ge graph";
    return nullptr;
  }
  if (build_cache_dir_.empty()) {
    MS_LOG(INFO) << "Option model_cache_mode " << cache_mode_ << " is not mem_opt and not load offline model or "
                 << kGeGraphCompilerCacheDir << " is empty, skip create small ge graph";
    return nullptr;
  }
  auto graph_it = ge_options.find(kGeGraphKey);
  if (graph_it == ge_options.end()) {
    MS_LOG(INFO) << "Cannot find option " << kGeGraphKey << ", skip create small ge graph";
    return nullptr;
  }
  auto graph_key = graph_it->second;
  auto idx_file_name = build_cache_dir_ + "/" + graph_key + ".idx";
  if (!UpdateOmCacheIdxFile(idx_file_name)) {
    return nullptr;
  }
  auto df_graph = GenExampleGraph(graph_key);
  if (df_graph == nullptr) {
    MS_LOG(WARNING) << "Failed to create small ge graph for graph " << graph_key << ", skip create small ge graph";
    return nullptr;
  }
  MS_LOG(INFO) << "Create small  ge graph for graph " << graph_key;
  return df_graph;
}

bool GeGraphExecutor::UpdateWeights(const std::vector<std::vector<std::shared_ptr<tensor::Tensor>>> &weights) {
  auto time1 = lite::GetTimeUs();
  if (init_graph_id_list_.empty()) {
    MS_LOG(ERROR) << "init graph id list is empty.";
    return false;
  }
  uint32_t init_graph_id = init_graph_id_list_[0];
  MS_LOG(INFO) << "init_graph_id: " << init_graph_id;
  if (update_weight_ptr_ == nullptr) {
    MS_LOG(ERROR) << "please init update weight class by build model.";
    return false;
  }
  std::vector<std::vector<std::shared_ptr<tensor::Tensor>>> new_weight_tensors;
  auto ret = update_weight_ptr_->UpdateConstantTensorData(weights, &new_weight_tensors);
  if (!ret) {
    MS_LOG(ERROR) << "update weight failed.";
    return false;
  }
  MS_LOG(DEBUG) << "ExecInitGraph start.";
  auto time2 = lite::GetTimeUs();
  MS_LOG(INFO) << "update weight prepare time: " << (time2 - time1) / kNumMicrosecondToMillisecond << " ms";

  // cppcheck-suppress cppcheckError
  for (size_t i = 0; i < new_weight_tensors.size(); i++) {
    std::vector<::ge::Tensor> ge_inputs;
    // cppcheck-suppress cppcheckError
    for (size_t j = 0; j < new_weight_tensors[i].size(); j++) {
      auto &input = new_weight_tensors[i][j];
      auto ge_tensor = device::ascend::TransformUtil::ConvertTensor(input, kOpFormat_NCHW, false);
      if (ge_tensor == nullptr) {
        MS_LOG(ERROR) << "Failed to converter input " << i << " ME Tensor to GE Tensor";
        return false;
      }
      ge_inputs.emplace_back(*ge_tensor);
    }
    std::vector<::ge::Tensor> ge_outputs;
    auto ge_status = ge_session_->RunGraph(init_graph_id, ge_inputs, ge_outputs);
    if (ge_status != ge::GRAPH_SUCCESS) {
      MS_LOG(ERROR) << "Exec init graph failed, graph id " << init_graph_id;
      return false;
    }
  }
  auto time3 = lite::GetTimeUs();
  MS_LOG(INFO) << "update weight run init graph time: " << (time3 - time2) / kNumMicrosecondToMillisecond << " ms";
  return true;
}

backend::ge_backend::DfGraphPtr GeGraphExecutor::CreateGeGraphOnline(
  const FuncGraphPtr &anf_graph, std::map<std::string, std::string> *ge_options_ptr) {
  MS_CHECK_TRUE_RET(ge_options_ptr != nullptr, nullptr);
  std::vector<std::string> extra_variables_names = {};
  if (enable_update_weight_ && update_weight_ptr_ != nullptr) {
    auto ret = update_weight_ptr_->CreateAddOpNodeForGraph(anf_graph);
    if (!ret) {
      MS_LOG(ERROR) << "CreateAddOpNodeForGraph failed.";
      return nullptr;
    }
    extra_variables_names = update_weight_ptr_->GetVariableParamsName(anf_graph);
    if (extra_variables_names.empty()) {
      MS_LOG(WARNING) << "GetVariableParamsName failed.";
      return nullptr;
    }
  }
  backend::ge_backend::TensorOrderMap params_vals;
  GetParams(anf_graph, &params_vals);
  backend::ge_backend::SetDynRefDataFunc dyn_ref_data_func = nullptr;
  auto dyn_kv_cache_info = GetDynKVCacheInfo();
  if (dyn_kv_cache_info.dynamic_kv_cache) {
    dyn_ref_data_func = [&dyn_kv_cache_info](const AnfNodePtr &node, const ShapeVector &org_shape) -> ShapeVector {
      return SetKVCacheShape(dyn_kv_cache_info.batch_size_dyn, dyn_kv_cache_info.seq_length_dyn,
                             dyn_kv_cache_info.kv_cache_layout, org_shape);
    };
  }

  MS_LOG(INFO) << "extra_variables_names size: " << extra_variables_names.size();
  auto converter = std::make_shared<backend::ge_backend::DfGraphConvertor>(anf_graph, "", ref_mode_flag_,
                                                                           extra_variables_names, dyn_ref_data_func);
  backend::ge_backend::BuildGraph(graph_name_, converter, params_vals);
  auto err_code = backend::ge_backend::ErrCode(converter);
  if (err_code != 0) {
    backend::ge_backend::ClearGraph();
    MS_LOG(ERROR) << "Convert df graph failed, err:" << err_code;
    return nullptr;
  }
  auto init_graph = backend::ge_backend::GetInitGraph(converter);
  if (init_graph != nullptr) {
    uint32_t init_graph_id = 0;
    if (!AddGraph(init_graph, {}, &init_graph_id)) {
      MS_LOG(ERROR) << "Failed to add init graph, graph name " << anf_graph->ToString();
      return nullptr;
    }
    if (enable_update_weight_ && update_weight_ptr_ != nullptr) {
      init_graph_id_list_.push_back(init_graph_id);
    }
    auto init_data_names = converter->GetInitDataNames();
    if (enable_update_weight_ && update_weight_ptr_ != nullptr) {
      if (!update_weight_ptr_->SetInitDataNames(init_data_names)) {
        MS_LOG(ERROR) << "set init data name failed.";
        return nullptr;
      }
    }
    // copy init weight to device
    if (!RunGeInitGraph(init_graph_id, init_data_names, params_vals)) {
      MS_LOG(ERROR) << "Failed to run init graph for " << anf_graph->ToString();
      return nullptr;
    }
    if (!enable_update_weight_) {
      ge_session_->RemoveGraph(init_graph_id);
    }
  } else {
    MS_LOG(INFO) << "There is no init graph for graph " << anf_graph->ToString();
  }
  if (ref_mode_flag_ != backend::ge_backend::RefModeFlag::kRefModeNone) {
    auto ref_data_names = converter->GetRefDataNames();
    std::vector<std::pair<std::string, tensor::TensorPtr>> ref_datas;
    std::transform(ref_data_names.begin(), ref_data_names.end(), std::back_inserter(ref_datas),
                   [&params_vals](auto &item) { return std::make_pair(item, params_vals.at(item)); });
    if (!InitRefDataContext(anf_graph, ref_datas, ge_options_ptr, context_, config_infos_)) {
      MS_LOG(ERROR) << "Failed to init refdata context";
      return nullptr;
    }
  }
  auto df_graph = backend::ge_backend::GetComputeGraph(converter);
  return df_graph;
}

void GeGraphExecutor::SetOptionsIntoOfflineModel(const std::map<std::string, std::string> &graph_options,
                                                 std::map<std::string, ValuePtr> *attr_map_ptr) {
  auto &attr_map = *attr_map_ptr;

  if (!build_cache_relative_dir_.empty()) {
    attr_map[lite::kNameAttrWeightDir] = MakeValue(build_cache_relative_dir_);
    MS_LOG(INFO) << "Set graph attr " << lite::kNameAttrWeightDir << " to " << build_cache_relative_dir_;
  }
  // ge session options
  auto find_set_option = [](const std::map<std::string, std::string> &from_options,
                            std::vector<std::string> *to_options, const std::string &option) {
    auto config_it = from_options.find(option);
    if (config_it != from_options.end()) {
      to_options->push_back(option);
      to_options->push_back(config_it->second);
    }
  };
  std::vector<std::string> session_save_options;
  find_set_option(session_options_, &session_save_options, "ge.externalWeight");
  attr_map[lite::kGeSessionOptionsSection] = MakeValue(session_save_options);

  std::vector<std::string> graph_save_options;
  find_set_option(graph_options, &graph_save_options, "ge.inputShape");
  find_set_option(graph_options, &graph_save_options, "ge.dynamicDims");
  find_set_option(graph_options, &graph_save_options, "ge.dynamicNodeType");
  attr_map[lite::kGeGraphOptionsSection] = MakeValue(graph_save_options);
}

bool GeGraphExecutor::LoadOnlineGraph(const FuncGraphPtr &anf_graph, uint32_t *graph_id) {
  std::map<std::string, std::string> extra_session_options;
  if (!cache_mode_.empty()) {
    if (!SetModelCacheDir(&extra_session_options)) {
      return false;
    }
  }
  if (!CreateSession(extra_session_options)) {
    MS_LOG(ERROR) << "Failed to create ge session";
    return false;
  }
  std::map<std::string, std::string> ge_options;
  GetGeGraphOptions(anf_graph, &ge_options);
  auto df_graph = CompileGraphCommon(anf_graph, &ge_options);
  if (df_graph == nullptr) {
    MS_LOG(ERROR) << "Input param graph is nullptr.";
    return false;
  }
  if (cache_mode_ == "mem_opt") {
    auto fake_df_graph = CreateFakeGraph(ge_options);
    if (fake_df_graph != nullptr) {
      df_graph = fake_df_graph;
    }
  }
  if (!AddGraph(df_graph, ge_options, graph_id)) {
    MS_LOG(ERROR) << "Failed to add compute graph, graph name " << anf_graph->ToString();
    return false;
  }
  return true;
}

backend::ge_backend::DfGraphPtr GeGraphExecutor::CompileGraphCommon(
  const FuncGraphPtr &anf_graph, std::map<std::string, std::string> *ge_options_ptr) {
  if (anf_graph == nullptr) {
    MS_LOG(ERROR) << "Input param graph is nullptr.";
    return nullptr;
  }
  lite::AdjustDuplicateNodeName(anf_graph);
  if (ge_options_ptr == nullptr) {
    MS_LOG(ERROR) << "Input param ge_options_ptr is nullptr.";
    return nullptr;
  }

#ifdef MSLITE_ENABLE_GRAPH_KERNEL
  auto param = ParseGraphKernelConfigs(config_infos_);
  if (param != nullptr) {
    auto rank_id = common::GetEnv("RANK_ID");
    if (rank_id.empty()) {
      auto ascend_device_info = GeUtils::GetAscendDeviceInfo(context_);
      if (ascend_device_info != nullptr) {
        auto rank_id_value = ascend_device_info->GetRankID();
        common::SetEnv("RANK_ID", std::to_string(rank_id_value).c_str());
      }
    }
    if (GraphKernelOptimize(anf_graph, param) != lite::RET_OK) {
      MS_LOG(ERROR) << "Run graphkernel optimization failed.";
      return nullptr;
    }
  }
#endif

  auto remove_load_pass = std::make_shared<opt::RemoveLoadPass>();
  remove_load_pass->Run(anf_graph);

  if (!UpdateGraphInputs(anf_graph)) {
    MS_LOG(ERROR) << "Failed to update graph inputs";
    return nullptr;
  }

  opt::UpdateManager(anf_graph);

  // Convert mindir attributes to inputs because of dynamic_shape operator.
  // For the transformed operators, the GE adapter only supports inputs but not attributes.
  auto args_to_attr_pass = std::make_shared<opt::AttrToArgsPass>();
  if (args_to_attr_pass == nullptr) {
    MS_LOG(ERROR) << "create AttrToArgsPass failed";
    return nullptr;
  }
  if (!args_to_attr_pass->Run(anf_graph)) {
    MS_LOG(ERROR) << "convert args to attr pass failed";
    return nullptr;
  }

  backend::ge_backend::DfGraphPtr df_graph = nullptr;
  auto func_type = anf_graph->get_attr(kAttrFuncType);
  is_data_flow_graph_ = func_type != nullptr && GetValue<std::string>(func_type) == kDataFlowGraphType;
  if (!is_data_flow_graph_) {
    df_graph = CreateGeGraphOnline(anf_graph, ge_options_ptr);
  } else {
    df_graph = GetDataFlowGraph(anf_graph, *ge_options_ptr);
  }
  return df_graph;
}

bool GeGraphExecutor::CompileGraph(const FuncGraphPtr &anf_graph, const std::map<string, string> &,
                                   uint32_t *graph_id) {
  MS_CHECK_TRUE_RET(graph_id != nullptr, false);
  uint32_t compute_graph_id = 0;
  if (CustomAscendUtils::IsCustomFuncGraph(anf_graph)) {
    MS_LOG(ERROR) << "Offline converted MindIR is not supported currently";
    return false;
  } else {
    auto ret = LoadOnlineGraph(anf_graph, &compute_graph_id);
    if (!ret) {
      MS_LOG(ERROR) << "Failed to load online model";
      return false;
    }
  }
  compute_graph_id_list_.push_back(compute_graph_id);
  *graph_id = compute_graph_id;
  if (ref_mode_flag_ != backend::ge_backend::RefModeFlag::kRefModeNone) {
    if (!BuildGraphRefMode(anf_graph, compute_graph_id, ge_session_, session_id_, device_id_)) {
      MS_LOG(ERROR) << "Failed to build ge graph with refdata";
      return false;
    }
  }
  std::vector<tensor::TensorPtr> orig_output;
  std::vector<std::string> output_names;
  FuncGraphUtils::GetFuncGraphOutputsInfo(anf_graph, &orig_output, &output_names);
  original_graph_outputs_[*graph_id] = orig_output;
  return true;
}

bool GeGraphExecutor::GetOneRealInputs(const FuncGraphPtr &anf_graph, std::vector<ge::Tensor> *ge_tensors_ptr) {
  std::vector<std::pair<std::string, ShapeVector>> input_shapes_configs;
  std::string input_shape_str;
  if (!GeDynamicUtils::GetGraphOneRealShapes(context_, config_infos_, &input_shapes_configs, &input_shape_str)) {
    MS_LOG(ERROR) << "Failed to get one real input shape";
    return false;
  }
  std::vector<tensor::TensorPtr> inputs;
  std::vector<std::string> input_names;
  FuncGraphUtils::GetFuncGraphInputsInfo(anf_graph, &inputs, &input_names);
  if (!input_shapes_configs.empty() && input_shapes_configs.size() != inputs.size()) {
    MS_LOG(ERROR) << "Input count " << input_shapes_configs.size()
                  << " get from input_shape of AscendDeviceInfo or config file != input count " << inputs.size()
                  << " got from graph";
    return false;
  }
  std::vector<::ge::Tensor> ge_inputs;
  // cppcheck-suppress cppcheckError
  for (size_t i = 0; i < inputs.size(); i++) {
    auto &input = inputs[i];
    auto input_name = input_names[i];
    if (!input_shapes_configs.empty()) {
      auto it = std::find_if(input_shapes_configs.begin(), input_shapes_configs.end(),
                             [&input_name](const auto &item) { return input_name == item.first; });
      if (it == input_shapes_configs.end()) {
        MS_LOG(ERROR) << "Cannot find input " << input_name << " in input_shape " << input_shape_str;
        return false;
      }
      input = std::make_shared<tensor::Tensor>(input->data_type(), it->second);
    } else if (GeDynamicUtils::IsDynamicInputShapes({input->shape_c()})) {
      MS_LOG(ERROR) << "Input " << i << " is dynamic shape " << input->shape_c()
                    << ", but there is no input shape specified in AscendDeviceInfo or config file";
      return false;
    }
    MS_LOG(INFO) << "Input " << i << " shape " << input->shape_c() << ", datatype " << input->data_type();
    auto ge_tensor = device::ascend::TransformUtil::ConvertTensor(input, kOpFormat_NCHW);
    if (ge_tensor == nullptr) {
      MS_LOG(ERROR) << "Failed to converter input " << i << " ME Tensor to GE Tensor";
      return false;
    }
    ge_inputs.emplace_back(*ge_tensor);
  }
  *ge_tensors_ptr = ge_inputs;
  return true;
}

bool GeGraphExecutor::AoeTuning(const FuncGraphPtr &anf_graph) {
  if (!CreateSession({})) {
    MS_LOG(ERROR) << "Failed to create ge session";
    return false;
  }
  std::map<std::string, std::string> ge_options;
  GetGeGraphOptions(anf_graph, &ge_options);
  auto df_graph = CompileGraphCommon(anf_graph, &ge_options);
  if (df_graph == nullptr) {
    MS_LOG(ERROR) << "Input param graph is nullptr.";
    return false;
  }
  std::vector<::ge::Tensor> ge_inputs;
  if (!GetOneRealInputs(anf_graph, &ge_inputs)) {
    MS_LOG(ERROR) << "Failed to get one real inputs";
    return false;
  }
  AoeApiTuning tuning;
  auto status = tuning.AoeTurningGraph(ge_session_, df_graph, ge_inputs, context_, config_infos_);
  if (status != kSuccess) {
    MS_LOG(ERROR) << "Failed to call AoeTurningGraph";
    return false;
  }
  return true;
}

bool GeGraphExecutor::RunGeInitGraph(uint32_t init_graph_id, const std::vector<std::string> &init_data_names,
                                     const backend::ge_backend::TensorOrderMap &params_vals) {
  std::vector<tensor::TensorPtr> init_data_tensors;
  for (auto &item : init_data_names) {
    auto it = params_vals.find(item);
    if (it == params_vals.end()) {
      MS_LOG(ERROR) << "Cannot find parameter " << item << " in parameter map";
      return false;
    }
    init_data_tensors.push_back(it->second);
  }
  MS_LOG(DEBUG) << "ExecInitGraph start.";
  std::vector<::ge::Tensor> ge_inputs;
  for (size_t i = 0; i < init_data_tensors.size(); i++) {
    auto &input = init_data_tensors[i];
    auto ge_tensor = device::ascend::TransformUtil::ConvertTensor(input, kOpFormat_NCHW, false);
    if (ge_tensor == nullptr) {
      MS_LOG(ERROR) << "Failed to converter input " << i << " ME Tensor to GE Tensor";
      return false;
    }
    ge_inputs.emplace_back(*ge_tensor);
  }
  std::vector<::ge::Tensor> ge_outputs;
  auto ge_status = ge_session_->RunGraph(init_graph_id, ge_inputs, ge_outputs);
  if (ge_status != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Exec init graph failed, graph id " << init_graph_id;
    return false;
  }
  MS_LOG(INFO) << "Exec init graph success, graph id " << init_graph_id;
  return true;
}

bool GeGraphExecutor::RunGeGraphAsync(uint32_t graph_id, const std::vector<::ge::Tensor> &inputs,
                                      std::vector<::ge::Tensor> *outputs) {
  bool is_finished = false;
  bool end_of_sequence = false;
  std::promise<void> promise;
  auto call_back = [outputs, &is_finished, &end_of_sequence, &promise](ge::Status ge_status,
                                                                       const std::vector<ge::Tensor> &ge_outputs) {
    if (ge_status == ge::GRAPH_SUCCESS) {
      *outputs = ge_outputs;
      is_finished = true;
    } else if (ge_status == ge::END_OF_SEQUENCE) {
      MS_LOG(ERROR) << "RunAsync out of range: End of sequence.";
      end_of_sequence = true;
    } else {
      MS_LOG(ERROR) << "RunAsync failed." << ge::GEGetErrorMsg();
    }
    promise.set_value();
    return;
  };
  if (ge_session_ == nullptr) {
    MS_LOG(ERROR) << "The GE session is null, can't run the graph!";
    return false;
  }
  ge::Status ret = ge_session_->RunGraphAsync(graph_id, inputs, call_back);
  if (ret != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Call GE RunGraphAsync Failed: " << ge::GEGetErrorMsg();
    return false;
  }
  auto future = promise.get_future();
  future.wait();
  if (end_of_sequence) {
    MS_LOG(ERROR) << "Failed to call GE RunGraphAsync: End of sequence";
    return false;
  }
  return is_finished;
}

bool GeGraphExecutor::RunDataFlowGraphAsync(uint32_t graph_id, const std::vector<::ge::Tensor> &inputs,
                                            std::vector<::ge::Tensor> *outputs) {
  ge::DataFlowInfo data_flow_info;
  int time_out = 3000;  // set the timeout to 3000s.
  auto ret = ge_session_->FeedDataFlowGraph(graph_id, inputs, data_flow_info, time_out);
  if (ret != ge::SUCCESS) {
    MS_LOG(ERROR) << "Feed input data failed.";
    return false;
  }
  ret = ge_session_->FetchDataFlowGraph(graph_id, *outputs, data_flow_info, time_out);
  if (ret != ge::SUCCESS) {
    MS_LOG(ERROR) << "Fetch output data failed.";
    return false;
  }
  return true;
}

bool GeGraphExecutor::RunGraph(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs,
                               std::vector<tensor::Tensor> *outputs,
                               const std::map<string, string> & /* compile_options */) {
  if (outputs == nullptr) {
    MS_LOG(ERROR) << " Input param is nullptr.";
    return false;
  }
  MS_LOG(INFO) << "Run ge graph [" << graph_id << "] with " << inputs.size() << " inputs";
  for (size_t i = 0; i < inputs.size(); i++) {
    auto &input = inputs[i];
    MS_LOG(INFO) << "Input " << i << " shape " << input.shape_c() << ", datatype " << input.data_type();
  }

  if (ref_mode_flag_ != backend::ge_backend::RefModeFlag::kRefModeNone) {
    return RunGraphRefMode(graph_id, inputs, outputs, ge_session_);
  }
  std::vector<::ge::Tensor> ge_inputs;
  for (size_t i = 0; i < inputs.size(); i++) {
    auto &input = inputs[i];
    auto ge_tensor =
      device::ascend::TransformUtil::ConvertTensor(std::make_shared<tensor::Tensor>(input), kOpFormat_NCHW, false);
    if (ge_tensor == nullptr) {
      MS_LOG(ERROR) << "Failed to converter input " << i << " ME Tensor to GE Tensor";
      return false;
    }
    ge_inputs.emplace_back(*ge_tensor);
  }
  auto ref_data_infos = GetRefDataInfos();
  std::transform(ref_data_infos.begin(), ref_data_infos.end(), std::back_inserter(ge_inputs),
                 [](const auto &item) { return item.ge_tensor; });
  std::vector<::ge::Tensor> ge_outputs;
  auto time_start = std::chrono::system_clock::now();
  auto ret = !is_data_flow_graph_ ? RunGeGraphAsync(graph_id, ge_inputs, &ge_outputs)
                                  : RunDataFlowGraphAsync(graph_id, ge_inputs, &ge_outputs);
  if (!ret) {
    MS_LOG(ERROR) << "Exec compute graph failed, graph id " << graph_id;
    return false;
  }
  auto time_cost =
    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now() - time_start).count();
  MS_LOG(INFO) << "Call GE RunGraph Success in " << time_cost << " us, graph id " << graph_id
               << " the GE outputs num is: " << ge_outputs.size();

  if (!outputs->empty()) {
    if (outputs->size() != ge_outputs.size()) {
      MS_LOG(ERROR) << "Invalid output size, outputs' size " << outputs->size() << "ge tensor size "
                    << ge_outputs.size();
      return false;
    }
    for (size_t i = 0; i < outputs->size(); ++i) {
      const auto &tensor = ge_outputs[i];
      auto &output = (*outputs)[i];
      if (output.Size() < LongToSize(UlongToLong(tensor.GetSize()))) {
        MS_LOG(EXCEPTION) << "Output node " << i << "'s mem size " << output.Size()
                          << " is less than actual output size " << tensor.GetSize();
      }
      if ((*outputs)[i].data_c() == nullptr) {
        MS_LOG(ERROR) << "Output data ptr is nullptr.";
        return false;
      }
      auto mem_ret = common::huge_memcpy(reinterpret_cast<uint8_t *>(output.data_c()), output.Size(), tensor.GetData(),
                                         tensor.GetSize());
      if (mem_ret != EOK) {
        MS_LOG(ERROR) << "Failed to copy output data, dst size: " << output.Size()
                      << ", src size: " << tensor.GetSize();
        return false;
      }
    }
  } else {
    for (size_t i = 0; i < ge_outputs.size(); i++) {
      auto &ge_tensor = ge_outputs[i];
      auto ms_tensor = ConvertGeTensorNoCopy(&ge_tensor, graph_id, i);
      if (ms_tensor == nullptr) {
        MS_LOG(ERROR) << "Failed to converter output " << i << " GE Tensor to ME Tensor";
        return false;
      }
      MS_LOG(INFO) << "Output " << i << " shape " << tensor::ShapeToString(ms_tensor->shape_c()) << ", datatype "
                   << ms_tensor->data_type();
      outputs->push_back(*ms_tensor);
    }
  }
  graph_inputs_[graph_id] = inputs;
  graph_outputs_[graph_id] = *outputs;
  MS_LOG(INFO) << "GE run graph " << graph_id << " end.";
  return true;
}

std::vector<tensor::Tensor> GeGraphExecutor::GetInputInfos(uint32_t graph_id) {
  return graph_inputs_.find(graph_id) != graph_inputs_.end() ? graph_inputs_.at(graph_id)
                                                             : std::vector<tensor::Tensor>();
}

tensor::TensorPtr GeGraphExecutor::ConvertGeTensorNoCopy(::ge::Tensor *ge_tensor_ptr, uint32_t graph_id, size_t idx) {
  MS_CHECK_TRUE_RET(ge_tensor_ptr != nullptr, nullptr);
  auto &ge_tensor = *ge_tensor_ptr;
  auto ge_tensor_desc = ge_tensor.GetTensorDesc();
  auto me_shape = device::ascend::TransformUtil::ConvertGeShape(ge_tensor_desc.GetShape());
  if (original_graph_outputs_.find(graph_id) == original_graph_outputs_.end()) {
    MS_LOG(ERROR) << "Graph original outputs with the given graph id is not found.";
    return nullptr;
  }
  auto original_outputs = original_graph_outputs_[graph_id];
  if (idx >= original_outputs.size()) {
    MS_LOG(ERROR) << "Graph output index is out of range.";
    return nullptr;
  }
  TypeId type_id = static_cast<TypeId>(original_outputs[idx]->data_type_c());
  if (type_id == kTypeUnknown) {
    MS_LOG(ERROR) << "Could not convert Ge Tensor because of unsupported data type: "
                  << static_cast<int>(ge_tensor_desc.GetDataType());
    return nullptr;
  }
  if (ge_tensor_desc.GetPlacement() != ::ge::kPlacementHost) {
    MS_LOG(ERROR) << "It is not supported that graph output data's placement is device now.";
    return nullptr;
  }
  auto &&ge_data_uni = ge_tensor.ResetData();
  auto deleter = ge_data_uni.get_deleter();
  auto ge_data = ge_data_uni.release();
  if (ge_data == nullptr) {
    MS_LOG(ERROR) << "Ge data cannot be nullptr";
    return nullptr;
  }
  constexpr int64_t kTensorAlignBytes = 64;
  if (reinterpret_cast<uintptr_t>(ge_data) % kTensorAlignBytes != 0) {
    MS_LOG(ERROR) << "Skip zero-copy ge tensor " << reinterpret_cast<uintptr_t>(ge_data)
                  << ", bytes not aligned with expected.";
    return nullptr;
  }
  int64_t elem_num = 1;
  for (size_t i = 0; i < me_shape.size(); ++i) {
    elem_num *= me_shape[i];
  }
  if (GetTypeByte(TypeIdToType(type_id)) * elem_num != ge_tensor.GetSize()) {
    MS_LOG(ERROR) << "Output datatype error! Output tensor size from GE RunGraph does not match.";
    return nullptr;
  }
  auto tensor_data = std::make_shared<TensorRefData>(ge_data, elem_num, ge_tensor.GetSize(), me_shape.size(), deleter);
  return std::make_shared<tensor::Tensor>(type_id, me_shape, tensor_data);
}

std::vector<tensor::Tensor> GeGraphExecutor::GetOutputInfos(uint32_t graph_id) {
  return graph_outputs_.find(graph_id) != graph_outputs_.end() ? graph_outputs_.at(graph_id)
                                                               : std::vector<tensor::Tensor>();
}

bool GeGraphExecutor::CreateAsCustomFuncGraph(const FuncGraphPtr &func_graph,
                                              const std::map<std::string, std::string> &graph_options) {
  Buffer buffer;
  auto files = ReadFileNames(build_cache_dir_);
  for (auto &file : files) {
    if (file.find(".om") != std::string::npos && file.find(graph_name_) != std::string::npos) {
      auto om_path = build_cache_dir_ + "/" + file;
      buffer = ReadFile(om_path);
      break;
    }
  }
  if (buffer.DataSize() == 0 || buffer.Data() == nullptr) {
    MS_LOG(ERROR) << "Failed to read model buffer file, model cache " << build_cache_dir_;
    return false;
  }
  std::map<std::string, ValuePtr> attr_map;
  SetOptionsIntoOfflineModel(session_options_, &attr_map);
  auto ref_datas = GetRefDataNames();
  auto dyn_kv_cache_info = GetDynKVCacheInfo();
  DynKVCacheSaveInfo save_info;
  save_info.seq_length_dyn = dyn_kv_cache_info.seq_length_dyn;
  save_info.batch_size_dyn = dyn_kv_cache_info.batch_size_dyn;
  save_info.kv_cache_layout = dyn_kv_cache_info.kv_cache_layout;
  if (!CustomAscendUtils::CreateCustomFuncGraph(func_graph, buffer, graph_name_, attr_map, ref_datas, save_info)) {
    MS_LOG(ERROR) << "Create custom func graph failed";
    return false;
  }
  return true;
}

bool GeGraphExecutor::OfflineBuildGraph(const FuncGraphPtr &graph) {
  if (ref_mode_flag_ == backend::ge_backend::RefModeFlag::kRefModeNone) {
    MS_LOG(INFO) << "parameter_as_refdata in ascend_context is none, skip offline build graph";
    return true;
  }
  MS_LOG(INFO) << "Set offline mode";
  std::map<std::string, std::string> extra_session_options;
  if (!SetOfflineBuildModelCacheDir(&extra_session_options)) {
    return false;
  }
  if (!CreateSession(extra_session_options)) {
    MS_LOG(ERROR) << "Failed to create ge session";
    return false;
  }

  if (!SetDynamicKVCache(graph)) {
    MS_LOG(ERROR) << "Failed to init dynamic KVCache info";
    return false;
  }
  uint32_t graph_id = 0;
  std::map<std::string, std::string> ge_options;
  GetGeGraphOptions(graph, &ge_options);
  auto df_graph = CompileGraphCommon(graph, &ge_options);
  if (df_graph == nullptr) {
    MS_LOG(ERROR) << "Input param graph is nullptr.";
    return false;
  }
  if (!AddGraph(df_graph, ge_options, &graph_id)) {
    MS_LOG(ERROR) << "Failed to add compute graph, graph name " << graph->ToString();
    return false;
  }
  compute_graph_id_list_.push_back(graph_id);
  MS_LOG(INFO) << "Call GE CompileGraph start, graph id " << graph_id;
  ge::Status ret = ge_session_->CompileGraph(graph_id);
  if (ret != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Call GE CompileGraph Failed: " << ge::GEGetErrorMsg();
    return false;
  }
  MS_LOG(INFO) << "Call GE CompileGraph end, graph id " << graph_id;
  if (!CreateAsCustomFuncGraph(graph, ge_options)) {
    MS_LOG(ERROR) << "Failed to CreateAsCustomFuncGraph";
    return false;
  }
  return true;
}

static std::shared_ptr<device::GraphExecutor> GeGraphExecutorCreator(const std::shared_ptr<Context> &ctx,
                                                                     const ConfigInfos &config_infos) {
  auto ge_executor = std::make_shared<GeGraphExecutor>(ctx, config_infos);
  if (ge_executor == nullptr || !ge_executor->Init()) {
    MS_LOG(ERROR) << "Failed to init GeGraphExecutor";
    return nullptr;
  }
  return ge_executor;
}

REG_DELEGATE(kAscend, kProviderGe, GeGraphExecutorCreator)
}  // namespace mindspore
