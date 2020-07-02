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
#ifndef MINDSPORE_CCSRC_SESSION_MIXED_SESSION_H
#define MINDSPORE_CCSRC_SESSION_MIXED_SESSION_H
#include <string>
#include <memory>
#include <vector>
#include "session/session_basic.h"
#include "session/kernel_graph.h"
#include "mindspore/lite/src/train/lite_kernel_runtime.h"
#include "session/session_factory.h"
namespace mindspore {
namespace session {
struct KernelRelation {
    std::string node_full_name;
    std::vector<tensor::Tensor *> input_tensor;
    std::vector<tensor::Tensor *> output_tensor;
    bool is_conv2D = false;
    CNodePtr cnode;
};
class TrainSession : public SessionBasic {
 public:
  TrainSession() : SessionBasic(){};
  ~TrainSession() override = default;
  void Init(uint32_t device_id) override {
    SessionBasic::Init(device_id);
    context_ = std::make_shared<Context>(kCPUDevice, device_id);
  }
  std::shared_ptr<KernelGraph> FooConstructKernelGraph(const FuncGraphPtr &func_graph);
  GraphId CompileGraph(NotNull<FuncGraphPtr> func_graph) override;
  GraphId CompileGraph(const AnfNodePtrList &lst, const AnfNodePtrList &outputs) override;
  GraphId CompileGraph(const char *model_buf, size_t size);
  void RunGraph(const GraphId &graph_id, const std::vector<tensor::TensorPtr> &inputs, VectorRef *outputs) override {};
  void RunGraph(const GraphId &graph_id, const std::vector<tensor::TensorPtr> &inputs, std::vector<tensor::TensorPtr> *outputs);

 private:
  int BuildKernelInputAndOutputFromFuncGraph(const KernelGraphPtr &kernel_graph);
  void SetKernelInfo(const KernelGraph *kernel_graph);
  void BuildKernel(const KernelGraph *kernel_graph);
  lite::cpu::LiteInferKernelRuntime runtime_;
  std::map<std::string, KernelRelation> kernel_relation_infos_;

};
MS_REG_SESSION(kCPUDevice, TrainSession);
}  // namespace session
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_SESSION_MIXED_SESSION_H
