/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_GE_GRAPH_EXECUTOR_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_GE_GRAPH_EXECUTOR_H_

#include <vector>
#include <string>
#include <memory>
#include <map>
#include <set>
#include <utility>
#include "include/model.h"
#include "backend/ge_backend/graph_ir/types.h"
#include "extendrt/session/lite_graph_executor.h"
#include "common/config_infos.h"
#include "backend/ge_backend/graph_ir/utils.h"
#include "extendrt/delegate/ascend_ge/ge_device_context.h"
#include "extendrt/delegate/ascend_ge/ge_memory_manager.h"
#include "extendrt/delegate/ascend_ge/ge_context_manager.h"
#include "extendrt/delegate/ascend_ge/update_weight.h"
#include "mindspore/lite/src/common/common.h"

namespace mindspore {
class GeGraphExecutor : public LiteGraphExecutor {
 public:
  GeGraphExecutor(const std::shared_ptr<mindspore::Context> &context, const ConfigInfos &config_infos)
      : context_(context), config_infos_(config_infos) {}
  ~GeGraphExecutor();

  bool CompileGraph(const FuncGraphPtr &graph, const std::map<string, string> &compile_options,
                    uint32_t *graph_id) override;

  bool RunGraph(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs, std::vector<tensor::Tensor> *outputs,
                const std::map<string, string> &compile_options) override;

  bool Resize(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs,
              const std::vector<ShapeVector> &dims) override {
    return true;
  }

  std::vector<tensor::Tensor> GetInputInfos(uint32_t graph_id) override;
  std::vector<tensor::Tensor> GetOutputInfos(uint32_t graph_id) override;
  bool Init();
  bool AoeTuning(const FuncGraphPtr &graph);
  bool OfflineBuildGraph(const FuncGraphPtr &graph);
  bool UpdateWeights(const std::vector<std::vector<std::shared_ptr<tensor::Tensor>>> &weights) override;

 private:
  std::shared_ptr<UpdateWeight> update_weight_ptr_ = nullptr;
  bool enable_update_weight_ = false;
  const std::shared_ptr<mindspore::Context> context_;
  ConfigInfos config_infos_;
  std::shared_ptr<ge::Session> ge_session_ = nullptr;
  std::map<std::string, std::string> session_options_;
  int64_t session_id_ = -1;
  uint32_t device_id_ = 0;
  std::vector<uint32_t> init_graph_id_list_;
  std::vector<uint32_t> compute_graph_id_list_;
  backend::ge_backend::RefModeFlag ref_mode_flag_ = backend::ge_backend::RefModeFlag::kRefModeNone;
  std::string cache_mode_;

  std::shared_ptr<GeDeviceContext> ge_global_context_ = nullptr;
  std::string graph_name_;
  std::string build_cache_dir_;
  std::string build_cache_relative_dir_;

  std::map<uint32_t, std::vector<tensor::Tensor>> graph_inputs_;
  std::map<uint32_t, std::vector<tensor::Tensor>> graph_outputs_;
  std::map<uint32_t, std::vector<tensor::TensorPtr>> original_graph_outputs_;
  bool is_data_flow_graph_ = false;

  void GetGeGraphOptions(const FuncGraphPtr &anf_graph, std::map<std::string, std::string> *ge_options);
  void GetGeSessionOptions(std::map<std::string, std::string> *ge_options);
  void GetGeSessionOptionsFromAscendContext(const std::map<std::string, std::string> &config,
                                            std::map<std::string, std::string> *ge_options_ptr);
  bool CreateSession(const std::map<std::string, std::string> &extra_options);
  int64_t GetSessionId();
  void GetParams(const FuncGraphPtr &anf_graph, backend::ge_backend::TensorOrderMap *param_tensors);

  bool AddGraph(const backend::ge_backend::DfGraphPtr &graph, const std::map<std::string, std::string> &options,
                uint32_t *graph_id);
  bool RunGeInitGraph(uint32_t init_graph_id, const std::vector<std::string> &init_data_names,
                      const backend::ge_backend::TensorOrderMap &params_vals);
  tensor::TensorPtr ConvertGeTensorNoCopy(::ge::Tensor *ge_tensor_ptr, uint32_t graph_id, size_t idx);

  static std::atomic_uint32_t global_graph_idx_;
  static uint32_t GetNextGraphIdx();

  bool RunGeGraphAsync(uint32_t graph_id, const std::vector<::ge::Tensor> &inputs, std::vector<::ge::Tensor> *outputs);
  bool RunDataFlowGraphAsync(uint32_t graph_id, const std::vector<::ge::Tensor> &inputs,
                             std::vector<::ge::Tensor> *outputs);

  backend::ge_backend::DfGraphPtr CompileGraphCommon(const FuncGraphPtr &graph,
                                                     std::map<std::string, std::string> *ge_options_ptr);

  backend::ge_backend::DfGraphPtr CreateGeGraphOnline(const FuncGraphPtr &anf_graph,
                                                      std::map<std::string, std::string> *ge_options_ptr);
  backend::ge_backend::DfGraphPtr CreateFakeGraph(const std::map<std::string, std::string> &ge_options);

  void SetOptionsIntoOfflineModel(const std::map<std::string, std::string> &graph_options,
                                  std::map<std::string, ValuePtr> *attr_map);

  bool LoadOnlineGraph(const FuncGraphPtr &anf_graph, uint32_t *graph_id);
  bool UpdateGraphInputs(const FuncGraphPtr &graph);

  bool GetOneRealInputs(const FuncGraphPtr &func_graph, std::vector<ge::Tensor> *ge_tensors);
  bool CreateAsCustomFuncGraph(const FuncGraphPtr &func_graph, const std::map<std::string, std::string> &graph_options);
  bool SetModelCacheDir(std::map<std::string, std::string> *session_options_ptr);
  bool SetOfflineBuildModelCacheDir(std::map<std::string, std::string> *session_options_ptr);
  bool InitRefModeConfig(const ConfigInfos &config_infos);
};
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_GE_GRAPH_EXECUTOR_H_
