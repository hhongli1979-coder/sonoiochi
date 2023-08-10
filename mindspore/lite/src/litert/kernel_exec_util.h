/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_EXEC_UTIL_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_EXEC_UTIL_H_
#include <vector>
#include <set>
#include "src/executor/kernel_exec.h"
#include "src/executor/sub_graph_kernel.h"
#include "src/litert/inner_context.h"

namespace mindspore::kernel {

class MS_API KernelExecUtil {
 public:
  template <typename Node>
  static std::vector<Node *> SubgraphInputNodes(const std::vector<Node *> &kernels) {
    std::vector<Node *> input_nodes;
    std::set<lite::Tensor *> all_out_tensors = AllOutTensor(kernels);
    for (const auto &kernel : kernels) {
      MS_ASSERT(kernel != nullptr);
      bool kernel_is_input = false;
      auto all_input_tensors = kernel->in_tensors();
      for (auto input : kernel->in_tensors()) {
        if (input->IsConst()) {
          continue;
        }
        if (all_out_tensors.find(input) != all_out_tensors.end()) {
          continue;
        }
        kernel_is_input = true;
        break;
      }
      if (kernel_is_input && !lite::IsContain(input_nodes, kernel)) {
        input_nodes.push_back(kernel);
      }
    }
    return input_nodes;
  }

  template <typename Node>
  static std::vector<Node *> SubgraphOutputNodes(const std::vector<Node *> &kernels) {
    std::set<Node *> all_kernels{};
    for (const auto &kernel : kernels) {
      (void)all_kernels.insert(kernel);
    }
    std::vector<Node *> output_nodes;
    // if kernel has no post-kernel, kernel is a graph output, it must be a subgraph output
    for (const auto &kernel : kernels) {
      MS_ASSERT(kernel != nullptr);
      if (kernel->is_model_output() || (kernel->out_kernels().empty() && !kernel->out_tensors().empty())) {
        if (!lite::IsContain(output_nodes, kernel)) {
          output_nodes.push_back(kernel);
        }
        continue;
      }
      if (std::any_of(kernel->out_kernels().begin(), kernel->out_kernels().end(),
                      [&all_kernels](Node *tmp) { return all_kernels.find(tmp) == all_kernels.end(); }) &&
          !lite::IsContain(output_nodes, kernel)) {
        output_nodes.push_back(kernel);
      }
    }
    return output_nodes;
  }

  template <typename Node>
  static int TopologicalSortNodes(std::vector<Node *> *nodes, std::vector<Node *> in_nodes = {}) {
    auto old_nodes = *nodes;
    if (in_nodes.empty()) {
      in_nodes = KernelExecUtil::SubgraphInputNodes(old_nodes);
    }
    nodes->clear();
    nodes->reserve(old_nodes.size());
    std::queue<Node *> kernel_queue;
    for (auto kernel : in_nodes) {
      if (std::all_of(kernel->in_kernels().begin(), kernel->in_kernels().end(),
                      [&](Node *in_kernel) { return (!lite::IsContain(old_nodes, in_kernel)); })) {
        kernel_queue.push(kernel);
      }
    }

    while (!kernel_queue.empty()) {
      auto cur_kernel = kernel_queue.front();
      (void)nodes->emplace_back(cur_kernel);
      kernel_queue.pop();
      if (cur_kernel == nullptr) {
        MS_LOG(ERROR) << "TopologicalSortKernels failed, nullptr in nodes.";
        return lite::RET_NULL_PTR;
      }
      auto next_kernels = cur_kernel->out_kernels();
      for (auto next_kernel : next_kernels) {
        if (!lite::IsContain(old_nodes, next_kernel)) {
          continue;
        }
        if (lite::IsContain(*nodes, next_kernel)) {
          MS_LOG(ERROR) << "TopologicalSortKernels failed, loop exist.";
          return lite::RET_ERROR;
        }
        auto in_kernels = next_kernel->in_kernels();
        if (std::all_of(in_kernels.begin(), in_kernels.end(), [&](Node *in_kernel) {
              return lite::IsContain(*nodes, in_kernel) || (!lite::IsContain(old_nodes, in_kernel));
            })) {
          kernel_queue.push(next_kernel);
        }
      }
    }
    if (nodes->size() != old_nodes.size()) {
      MS_LOG(ERROR) << "TopologicalSortKernels failed, kernels size before sort: " << old_nodes.size()
                    << ", kernels size after sort: " << nodes->size();
      return lite::RET_ERROR;
    }
    return lite::RET_OK;
  }
  static std::vector<lite::Tensor *> SubgraphInputTensors(const std::vector<KernelExec *> &kernels);
  static std::vector<lite::Tensor *> SubgraphOutputTensors(const std::vector<KernelExec *> &kernels);
  static void InitTensorInitRefCount(const std::vector<KernelExec *> &kernels);
  static bool IsSwitchTypeCall(LiteRTKernelExec *kernel);
  static bool IsNonTailCall(const LiteRTKernelExec *node);
  static bool IsTailCall(const LiteRTKernelExec *node);
  static std::vector<LiteRTKernelExec *> GetCallInputPartials(const LiteRTKernelExec *call_node);
  static LiteRTKernelExec *GetPartialOutputCall(const LiteRTKernelExec *partial_node);
  static bool IsNonTailCallSubGraph(LiteRTKernelExec *kernel);
  static bool IsTailCallSubGraph(LiteRTKernelExec *kernel);
  static std::vector<LiteRTKernelExec *> GetCallInputPartialsCorrespondingOutputSubgraph(LiteRTKernelExec *call_node);
  static KernelExec *GetInputsSpecificNode(const KernelExec *kernel, const schema::PrimitiveType &primitive_type);
  static bool InputsContainsSpecificNode(const KernelExec *kernel, const schema::PrimitiveType &primitive_type);
  // find in_kernels_ and out_kernels of kernel, sub_graph and nodes_ in sub_graph
  template <typename Node>
  static void FindAllInoutKernels(const std::vector<Node *> &kernels) {
    std::unordered_map<lite::Tensor *, Node *> tensor_pre_kernel;
    std::unordered_map<lite::Tensor *, std::vector<Node *>> tensor_post_kernels;
    for (auto *kernel : kernels) {
      for (auto *tensor : kernel->out_tensors()) {
        tensor_pre_kernel[tensor] = kernel;
      }
      for (auto *tensor : kernel->in_tensors()) {
        (tensor_post_kernels[tensor]).push_back(kernel);
      }
    }

    for (auto *kernel : kernels) {
      kernel->set_in_kernels({});
      for (auto *tensor : kernel->in_tensors()) {
        auto iter = tensor_pre_kernel.find(tensor);
        if (iter != tensor_pre_kernel.end() && kernel != iter->second) {
          kernel->AddInKernel(iter->second);
        }
      }
      kernel->set_out_kernels({});
      for (auto *tensor : kernel->out_tensors()) {
        auto iter = tensor_post_kernels.find(tensor);
        if (iter != tensor_post_kernels.end()) {
          for (auto *find_kernel : iter->second) {
            if (kernel == find_kernel) {
              continue;
            }
            kernel->AddOutKernel(find_kernel);
          }
        }
      }
    }
  }
  static void FindAllInoutKernelsInSubgraphKernel(const std::vector<KernelExec *> &kernels);
  template <typename Node>
  static Node *FindInKernelForInTensor(const Node *kernel, lite::Tensor *tensor) {
    for (auto in_kernel : kernel->in_kernels()) {
      auto in_node = reinterpret_cast<Node *>(in_kernel);
      if (lite::IsContain(in_node->out_tensors(), tensor)) {
        return in_node;
      }
    }
    return nullptr;
  }
  template <typename Node>
  static std::vector<Node *> FindOutKernelsForOutTensor(const Node *kernel, lite::Tensor *tensor) {
    MS_CHECK_TRUE_RET(kernel != nullptr, {});
    std::vector<Node *> out_kernels;
    for (auto out_kernel : kernel->out_kernels()) {
      auto out_node = reinterpret_cast<Node *>(out_kernel);
      if (lite::IsContain(out_node->in_tensors(), tensor)) {
        out_kernels.push_back(out_node);
      }
    }
    return out_kernels;
  }
  static KernelExec *FindInKernelForTensorInSubGraph(lite::Tensor *tensor, SubGraphKernel *graph);
  static std::vector<KernelExec *> FindOutKernelsForTensorInSubGraph(lite::Tensor *tensor, SubGraphKernel *graph);
  static int SetKernelTensorDataType(const kernel::KernelExec *kernel);
  static SubGraphKernel *CreateSubGraphKernel(const std::vector<KernelExec *> &kernels,
                                              const std::vector<lite::Tensor *> *in_tensors,
                                              const std::vector<lite::Tensor *> *out_tensors, SubGraphType type,
                                              const lite::InnerContext &context, int schema_version);
  static int ReplaceSubGraphNodesInTensor(KernelExec *kernel, const lite::Tensor *old_tensor, lite::Tensor *new_tensor);
  static int ReplaceSubGraphNodesOutTensor(KernelExec *kernel, const lite::Tensor *old_tensor,
                                           lite::Tensor *new_tensor);
  static bool IsOutputSubGraph(const KernelExec *subgraph_kernel);
  static SubGraphKernel *BelongToWhichSubGraph(const std::vector<KernelExec *> &subgraphs, KernelExec *kernel);

 private:
  static std::set<lite::Tensor *> AllOutTensor(const std::vector<KernelExec *> &kernels);
};

}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_EXEC_UTIL_H_
