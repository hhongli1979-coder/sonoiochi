/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_EXECUTION_PLAN_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_EXECUTION_PLAN_H_

#include <memory>
#include <utility>
#include <vector>
#include <unordered_map>

#include "infer/execution_plan.h"
#include "src/executor/sub_graph_kernel.h"
#include "include/api/status.h"

namespace mindspore::lite {
class ExecutionPlan : public infer::abstract::ExecutionPlan {
 public:
  ExecutionPlan() = default;
  ~ExecutionPlan() override;

  Status InferShape();

  std::vector<InferKernel *> GetKernels() { return kernels_; }

  size_t GetKernelSize() { return kernels_.size(); }

  void SetKernels(std::vector<InferKernel *> kernels) { this->kernels_ = std::move(kernels); }

  void AddKernel(InferKernel *kernel) override { this->kernels_.emplace_back(kernel); }

  FuncGraphPtr GetFuncGraph() override { return func_graph_; }

  void SetFuncGraph(FuncGraphPtr func_graph) override { func_graph_ = func_graph; }

  std::vector<InferTensor *> GetInputs() override { return inputs_; }

  size_t GetInputSize() { return inputs_.size(); }

  void SetInputs(const std::vector<InferTensor *> &inputs) override { inputs_ = inputs; }

  std::vector<InferTensor *> GetOutputs() override { return outputs_; }

  size_t GetOutputSize() { return outputs_.size(); }

  void SetOutputs(const std::vector<InferTensor *> &outputs) override { outputs_ = outputs; }

  std::shared_ptr<InferContext> GetContext() override { return context_; }

  void SetContext(std::shared_ptr<InferContext> context) override { context_ = context; }

  const infer::abstract::KernelCallBack &GetKernelBeforeCallBack() override { return before_; }

  void SetKernelBeforeCallBack(const infer::abstract::KernelCallBack &callback) override { before_ = callback; }

  const infer::abstract::KernelCallBack &GetKernelAfterCallBack() override { return after_; }

  void SetKernelAfterCallBack(const infer::abstract::KernelCallBack &callback) override { after_ = callback; }

  void SetInputsMap(std::unordered_map<InferTensor *, InferTensor *> *input_isolate_map) {
    if (input_isolate_map_ != nullptr) {
      for (auto iter : *input_isolate_map_) {
        link_info_.erase(iter.second);
      }
      delete input_isolate_map_;
    }
    input_isolate_map_ = input_isolate_map;
    for (auto iter : *input_isolate_map_) {
      link_info_[iter.second] = iter.first;
    }
  }

  std::unordered_map<InferTensor *, InferTensor *> *GetInputsMap() { return input_isolate_map_; }

  void SetOutputsMap(std::unordered_map<InferTensor *, InferTensor *> *output_isolate_map) {
    if (output_isolate_map_ != nullptr) {
      for (auto iter : *output_isolate_map_) {
        link_info_.erase(iter.first);
      }
      delete output_isolate_map_;
    }
    output_isolate_map_ = output_isolate_map;
    for (auto iter : *output_isolate_map_) {
      link_info_[iter.first] = iter.second;
    }
  }

  std::unordered_map<InferTensor *, InferTensor *> *GetOutputsMap() { return output_isolate_map_; }

  std::vector<InferKernel *> ToKernelList() override;

  bool PrepareKernels();

 private:
  bool MallocTensorData(InferKernel *kernel);
  void SyncTensorInfoBetweenLinkInfo(const std::vector<InferTensor *> &src_tensors);

 private:
  std::vector<InferKernel *> kernels_;
  FuncGraphPtr func_graph_;
  std::vector<InferTensor *> inputs_;
  std::vector<InferTensor *> outputs_;
  std::shared_ptr<InferContext> context_;
  infer::abstract::KernelCallBack before_;
  infer::abstract::KernelCallBack after_;
  std::unordered_map<InferTensor *, InferTensor *> *input_isolate_map_ = nullptr;
  std::unordered_map<InferTensor *, InferTensor *> *output_isolate_map_ = nullptr;
  std::unordered_map<InferTensor *, InferTensor *> link_info_{};
};

using ExecutionPlanPtr = std::shared_ptr<ExecutionPlan>;
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_SRC_EXTENDRT_EXECUTION_PLAN_H_
