/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include <sstream>
#include <set>
#include "utils/file_utils.h"
#include "transform/graph_ir/df_graph_manager.h"
#include "transform/graph_ir/aoe_util.h"
#include "utils/ms_context.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/phase.h"
#ifndef ENABLE_LITE_ACL
#include "include/common/utils/python_adapter.h"
#endif
#include "include/common/utils/compile_cache_context.h"
#include "include/common/debug/common.h"

namespace mindspore {
namespace transform {
Status DfGraphManager::AddGraph(const std::string &name, const DfGraphPtr &graph_ptr,
                                const DfGraphConfig &graph_config) {
  std::lock_guard<std::mutex> lg(lock_);
  if (name.empty()) {
    MS_LOG(ERROR) << "The graph name is null, add graph failed";
    return Status::INVALID_ARGUMENT;
  }

  if (graph_ptr == nullptr) {
    MS_LOG(INFO) << "The new graph {" << name << "}'s pointer is null, cannot add graph.";
    return Status::INVALID_ARGUMENT;
  }

  int id = GenerateId();
  OptionMap new_options = graph_config.options_;
  auto ms_context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context_ptr);
  auto device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {ms_context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET),
     ms_context_ptr->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
  MS_EXCEPTION_IF_NULL(device_context);
  auto soc_version = ms_context_ptr->ascend_soc_version();
  auto precision_mode = device_context->GetPrecisionMode();
  if (precision_mode != "") {
    (new_options)["ge.exec.precision_mode"] = precision_mode;
    MS_LOG(INFO) << "Set precision_mode " << precision_mode << " by user.";
  } else if (graph_config.is_cloud_ && !IsTwoPhaseInfer()) {
    if (soc_version == "ascend910b" || soc_version == "ascend910_93") {
      (new_options)["ge.exec.precision_mode"] = "must_keep_origin_dtype";
      MS_LOG(INFO) << "Set precision_mode must_keep_origin_dtype, soc_version is " << soc_version << ".";
    } else {
      (new_options)["ge.exec.precision_mode"] = "allow_fp32_to_fp16";
      MS_LOG(INFO) << "Set precision_mode allow_fp32_to_fp16, soc_version is " << soc_version << ".";
    }
  } else {
    (new_options)["ge.exec.precision_mode"] = "force_fp16";
    MS_LOG(INFO) << "Set precision_mode force_fp16, soc_version is " << soc_version << ".";
  }
  auto &compile_cache_context = CompileCacheContext::GetInstance();
  auto init_compile_cache = compile_cache_context.init_compile_cache();
  auto dep_files_hash = compile_cache_context.CompileCacheDepFilesHash();
  if (CompileCacheEnable() && init_compile_cache) {
    auto ge_graph_key = IsEnableRefMode() ? name : std::to_string(id);
    if (!dep_files_hash.empty()) {
      ge_graph_key = dep_files_hash + "_" + ge_graph_key;
    }
    ge_graph_key = NormalizeString(ge_graph_key);
    new_options.insert_or_assign(kGeGraphKey, ge_graph_key);
    auto ge_cache_path = Common::GetCompilerCachePath() + kGeCache;
    (void)mindspore::FileUtils::CreateNotExistDirs(ge_cache_path, true);
    new_options.insert_or_assign(kGeGraphCompilerCacheDir, ge_cache_path);
    MS_LOG(INFO) << "Use GE graph compile cache, GE graph compile cache dir: " << ge_cache_path
                 << ", the ge.graph_key is " << ge_graph_key;
  }

  DfGraphWrapperPtr wrap_ptr = std::make_shared<DfGraphWrapper>(name, id, graph_ptr, new_options);
  wrap_ptr->export_air_ = graph_config.export_air_;
  auto ret = graphs_.emplace(name, wrap_ptr);
  if (!ret.second) {
    MS_LOG(WARNING) << "The graph name:{ " << name << " }is already exists! The old graph will be overwritten!!";
    ret.first->second = wrap_ptr;
  }
  MS_LOG(INFO) << "Add graph " << name << " to GraphManager success!";
  return Status::SUCCESS;
}

void DfGraphManager::AoeGeGraph() {
  std::set<string> wait_optimize_graphs_ = AoeUtil::GetInstance().GetWaitOptimizeGraph();
  if (wait_optimize_graphs_.empty()) {
    return;
  }
  MS_LOG(DEBUG) << "start optimized graph";
  std::set<string> optimized_graph_names_;
#ifndef ENABLE_LITE_ACL
  py::gil_scoped_release release;
#endif

  for (auto &graph_name : wait_optimize_graphs_) {
    auto wrapper = GetGraphByName(graph_name);
    MS_EXCEPTION_IF_NULL(wrapper);
    if (AoeUtil::GetInstance().IsSaveOptimizedGraph(wrapper->id_)) {
      continue;
    }
    Status status = AoeUtil::GetInstance().AoeOnlineGeGraph(GetGeSession(), wrapper->graph_ptr_);
    if (status == FAILED) {
      MS_LOG(ERROR) << "AOE tuning failed, graph name is " << graph_name << " id :" << wrapper->id_;
      return;
    }
    AoeUtil::GetInstance().SaveOptimizedGraph(wrapper->id_);
    optimized_graph_names_.insert(graph_name);
    MS_LOG(DEBUG) << "Optimized Graph " << graph_name << " success";
  }
  AoeUtil::GetInstance().RemoveWaitOptimizedGraph(optimized_graph_names_);
  optimized_graph_names_.clear();
  MS_LOG(DEBUG) << "optimized graph end";
}

}  // namespace transform
}  // namespace mindspore
