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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_TBE_KERNEL_COMPILE_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_TBE_KERNEL_COMPILE_H_
#include <string>
#include <map>
#include <tuple>
#include <set>
#include <memory>
#include <vector>
#include <utility>
#include "ir/anf.h"
#include "backend/kernel_compiler/kernel.h"
#include "backend/kernel_compiler/kernel_fusion.h"
#include "backend/kernel_compiler/tbe/tbe_kernel_build.h"
#include "backend/session/kernel_graph.h"

namespace mindspore {
namespace kernel {
namespace ascend {
using JsonNameMap = std::map<int64_t, std::string>;
struct TargetJobStatus {
  int target_job_id;
  std::string job_status;
  std::string except_msg;
  std::string json_name;
};

//
struct KernelBuildTaskInfo {
  AnfNodePtr node;
  std::string processor;
  std::string json_name;
  nlohmann::json build_json;
  std::vector<size_t> input_size_list;
  std::vector<size_t> output_size_list;
  int64_t scope_id;
};

struct TaskInfo {
  AnfNodePtr node;
  std::string json_name;
  nlohmann::json build_json;
  int task_id;
};

struct PreBuildResult {
  AnfNodePtr node;
  std::string json_name;
  kernel::FusionType fusion_type;
  nlohmann::json output_data_desc;
};

struct KernelIOSizeInfo {
  std::string json_name;
  std::vector<size_t> input_size_list;
  std::vector<size_t> output_size_list;
};

class TbeKernelCompileManager {
 public:
  static TbeKernelCompileManager &GetInstance() {
    static TbeKernelCompileManager instance;
    if (!instance.tbe_init_flag_) {
      instance.TbeInitialize();
    }
    return instance;
  }
  void TbeInitialize();
  void TbeFinalize();
  // kernel select
  std::string TbeOpSelectFormat(const AnfNodePtr &node);
  bool TbeOpCheckSupported(const AnfNodePtr &node);

  // single op compile
  bool TbeSingleOpCompile(const std::vector<AnfNodePtr> &anf_nodes, const std::string &job_type = "Compile");
  // pre build
  void TbePreBuild(const KernelGraphPtr &kernel_graph);
  void GenKernelMod(const std::vector<CNodePtr> &anf_nodes);

  // fusion op compile
  JsonNameMap TbeFusionOpCompile(const std::vector<FusionScopeInfo> &fusion_scopes);

  void ResetOldTask();

 private:
  TbeKernelCompileManager() = default;
  ~TbeKernelCompileManager();
  // tbe kernel build client interface
  std::string ProcessTbeJob(const nlohmann::json &kernel_json);
  // 保存算子编译json信息
  // save tbe build json info
  void SaveSingleKernelBuildJson(const AnfNodePtr &node, const nlohmann::json &json, const std::string &json_name,
                                 const std::string &job_type);
  // save all build task: pre-build, single-build, fusion-build
  void SaveTaskInfo(const AnfNodePtr &node, const nlohmann::json &json, const std::string &json_name, int task_id);
  // after job build, save some result info
  // for 'pre-build', save op-pattern and output_data_desc;
  // for 'dynamic', save compile_res
  void TaskFinishProcess(int task_id, const std::string &compile_info, const std::string &job_type);
  // save op-pattern and output_data_desc;
  void PreTaskFinishProcess(int task_id, const std::string &pre_build_result);

  void QueryFinishJob(const std::string &type);
  // single op build/pre-build
  void ParseTargetJobStatus(const std::string &type, const std::string &job_result, std::vector<int> *success_job);
  void SameOpPrebuildResultLoad();
  void GetAllTbeNodes(const std::shared_ptr<session::KernelGraph> &kernel_graph, std::vector<AnfNodePtr> *tbe_nodes);
  void PrintProcessLog(const nlohmann::json &json, int adjust_log_level);
  void JsonAssemble(const std::string &job_type, const nlohmann::json &src_json, nlohmann::json *dst_json);
  void PrintInitResult(const nlohmann::json &json);
  void PrintCompileResult(const nlohmann::json &json);
  std::string OpSelectAndCheckResultProcess(const nlohmann::json &json, const AnfNodePtr &node);
  void QueryResultProcess(const nlohmann::json &json, TargetJobStatus *task_info);
  nlohmann::json TurnStrToJson(const std::string &str) const;
  void SaveIOSizeInfo(const nlohmann::json &json, const std::string &json_name, const std::string &job_type,
                      const std::vector<AnfNodePtr> &output_nodes = {});

  // init flag
  static bool tbe_init_flag_;
  // tune flag
  static bool is_tune_flag_;
  // single op had build
  std::set<std::string> single_processed_kernels_;
  // fusion op had build
  std::set<std::string> fusion_processed_kernels_;
  // if op_debug_level is "1", skip tbe compile cache and rebuild again.
  std::string op_debug_level_;
  // id_node pair for node trace
  std::map<int, AnfNodePtr> job_id_to_node_;
  // id_task, all build jobs
  std::map<int, TaskInfo> task_map_;
  // pre build result
  std::map<std::string, PreBuildResult> prebuild_res_map_;
  // single op had build
  std::vector<KernelBuildTaskInfo> single_kernel_build_task_info_list_;
  //
  std::map<std::string, KernelIOSizeInfo> kernel_io_size_info_;
};
}  // namespace ascend
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_TBE_KERNEL_COMPILE_H_
