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

#include "src/scheduler.h"
#include <map>
#include <string>
#include <vector>
#include <set>
#include "include/errorcode.h"
#include "src/common/graph_util.h"
#include "src/common/utils.h"
#include "src/kernel_registry.h"
#include "src/sub_graph_kernel.h"
#if SUPPORT_GPU
#include "src/runtime/kernel/opencl/subgraph_opencl_kernel.h"
#include "src/runtime/opencl/opencl_runtime.h"
#endif

namespace mindspore::lite {
using kernel::KERNEL_ARCH::kCPU;
using kernel::KERNEL_ARCH::kGPU;

int Scheduler::Schedule() {
  int ret = InferShape(model_, tensors_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "op infer shape failed.";
    return ret;
  }
  ret = BuildKernels();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "init op to kernel failed.";
    return ret;
  }

  kernel::LiteKernelUtil::InitIOKernels(*kernels_);

  ret = ConstructSubGraphs();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "ConstructSubGraphs failed.";
    return ret;
  }

  kernel::LiteKernelUtil::InitIOKernels(*kernels_);

  MS_LOG(DEBUG) << "schedule kernels success.";
  return RET_OK;
}

int Scheduler::ReSizeKernels(const std::vector<kernel::LiteKernel *> &kernels) {
  bool infer_shape_interrupt = false;
  for (auto kernel : kernels) {
    if (kernel == nullptr) {
      MS_LOG(ERROR) << "input kernel is nullptr!";
      return RET_ERROR;
    }
    if (kernel->subgraph_type() == kernel::kNotSubGraph) {
      MS_LOG(ERROR) << "All node in graph should be sub_graph";
      return RET_ERROR;
    }
    auto sub_graph = reinterpret_cast<kernel::SubGraphKernel *>(kernel);
    if (sub_graph == nullptr) {
      MS_LOG(ERROR) << "node " << kernel->name() << " is neither a kernel or a sub_graph";
      return RET_ERROR;
    }
    auto ret = sub_graph->ReSize(infer_shape_interrupt);
    if (ret == RET_INFER_INVALID) {
      MS_LOG(INFO) << "InferShape is interrupted";
      infer_shape_interrupt = true;
      continue;
    }
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "ReSize node " << kernel->name() << " failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int Scheduler::InferShape(const lite::Model *model, std::vector<Tensor *> *tensors) {
  MS_ASSERT(model != nullptr);
  MS_ASSERT(tensors != nullptr);
  bool infer_shape_interrupt = false;
  uint32_t kernelCount = model->all_nodes_.size();
  for (uint32_t i = 0; i < kernelCount; ++i) {
    auto node = model->all_nodes_[i];
    MS_ASSERT(node != nullptr);
    std::vector<Tensor *> inputs;
    std::vector<Tensor *> outputs;
    auto in_size = node->input_indices_.size();
    inputs.reserve(in_size);
    for (size_t j = 0; j < in_size; ++j) {
      inputs.emplace_back(tensors->at(node->input_indices_[j]));
    }
    auto out_size = node->output_indices_.size();
    outputs.reserve(out_size);
    for (size_t j = 0; j < out_size; ++j) {
      outputs.emplace_back(tensors->at(node->output_indices_[j]));
    }
    auto *primitive = node->primitive_;
    if (primitive == nullptr) {
      MS_LOG(ERROR) << "Op " << node->name_ << " should exist in model!";
      return RET_ERROR;
    }
    primitive->SetInferFlag(!infer_shape_interrupt);
    auto ret = primitive->InferShape(inputs, outputs);
    if (ret == RET_INFER_INVALID) {
      MS_LOG(INFO) << "InferShape shouldn't be done before runtime, name: " << node->name_
                   << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(primitive->Type()))
                   << "flag set to false.";
      primitive->SetInferFlag(false);
      infer_shape_interrupt = true;
    } else if (ret != RET_OK) {
      MS_LOG(ERROR) << "InferShape failed, name: " << node->name_ << ", type: "
                    << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(primitive->Type()));
      return RET_INFER_ERR;
    }
  }

  return RET_OK;
}

int Scheduler::BuildKernels() {
  MS_ASSERT(model != nullptr);
  MS_ASSERT(tensors != nullptr);
  uint32_t kernelCount = model_->all_nodes_.size();
  auto graph_output_node_indexes = GetGraphOutputNodes(model_);
  for (uint32_t i = 0; i < kernelCount; ++i) {
    auto node = model_->all_nodes_[i];
    MS_ASSERT(node != nullptr);
    std::vector<Tensor *> inputs;
    std::vector<Tensor *> outputs;
    auto in_size = node->input_indices_.size();
    inputs.reserve(in_size);
    for (size_t j = 0; j < in_size; ++j) {
      inputs.emplace_back(tensors_->at(node->input_indices_[j]));
    }
    auto out_size = node->output_indices_.size();
    outputs.reserve(out_size);
    for (size_t j = 0; j < out_size; ++j) {
      outputs.emplace_back(tensors_->at(node->output_indices_[j]));
    }
    auto *primitive = node->primitive_;
    MS_ASSERT(primitive != nullptr);
    auto *kernel = this->ScheduleNode(inputs, outputs, primitive, node);
    if (kernel == nullptr) {
      MS_LOG(ERROR) << "ScheduleNode return nullptr, name: " << node->name_ << ", type: "
                    << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(primitive->Type()));
      return RET_ERROR;
    }
    SetKernelTensorDataType(kernel);
    kernel->set_name(node->name_);
    kernel->set_is_model_output(IsContain(graph_output_node_indexes, size_t(i)));
    kernels_->emplace_back(kernel);
  }

  return RET_OK;
}

int Scheduler::ConstructSubGraphs() {
  auto old_kernels = *kernels_;
  kernels_->clear();
  std::map<const kernel::LiteKernel *, int> group_kernels;
  std::map<int, std::set<int>> dependency;
  std::vector<kernel::LiteKernel *> head_kernels;
  head_kernels.push_back(nullptr);
  int group_size = 1;

  // pre group
  for (auto kernel : old_kernels) {
    auto kernel_inputs = kernel->in_kernels();
    if (kernel_inputs.empty() || GetKernelSubGraphType(kernel) != GetKernelSubGraphType(kernel_inputs.front()) ||
        std::any_of(kernel_inputs.begin(), kernel_inputs.end(), [&](kernel::LiteKernel *local_kernel) {
          return group_kernels[local_kernel] != group_kernels[kernel_inputs.front()];
        })) {
      head_kernels.push_back(kernel);
      group_kernels[kernel] = group_size;
      ++group_size;
      std::set<int> pre_running;
      for (auto &in_kernel : kernel_inputs) {
        pre_running.insert(group_kernels[in_kernel]);
      }
      dependency[group_kernels[kernel]] = pre_running;
      continue;
    } else {
      group_kernels[kernel] = group_kernels[kernel_inputs.front()];
    }
  }
  std::vector<int> diff_value(group_size);

  // update dependence
  for (int i = 1; i < group_size; ++i) {
    if (dependency.find(i) == dependency.end()) {
      continue;
    }
    std::set<int> all_pre;
    all_pre.insert(dependency[i].begin(), dependency[i].end());
    for (auto &val : dependency[i]) {
      all_pre.insert(dependency[val].begin(), dependency[val].end());
    }
    dependency[i] = all_pre;
  }

  // fusion for head_kernels
  for (size_t i = 1; i < head_kernels.size(); ++i) {
    if (head_kernels[i]->in_kernels().size() <= 1) {
      continue;
    }
    for (const auto &in_kernel : head_kernels[i]->in_kernels()) {
      if (GetKernelSubGraphType(in_kernel) != GetKernelSubGraphType(head_kernels[i])) {
        continue;
      }
      // obtain group set which fusing with in_kernel
      std::set<int> fusion_with_in_kernel;
      for (const auto &other_kernel : head_kernels[i]->in_kernels()) {
        if (group_kernels[other_kernel] + diff_value[group_kernels[other_kernel]] ==
            group_kernels[in_kernel] + diff_value[group_kernels[in_kernel]]) {
          fusion_with_in_kernel.insert(group_kernels[other_kernel]);
        }
      }
      // decide whether fusing or not
      bool is_back = true;
      for (const auto &other_kernel : head_kernels[i]->in_kernels()) {
        if (group_kernels[other_kernel] + diff_value[group_kernels[other_kernel]] ==
            group_kernels[in_kernel] + diff_value[group_kernels[in_kernel]]) {
          continue;
        }
        std::set<int> intersection;
        std::set_intersection(
          fusion_with_in_kernel.begin(), fusion_with_in_kernel.end(), dependency[group_kernels[other_kernel]].begin(),
          dependency[group_kernels[other_kernel]].end(), std::inserter(intersection, intersection.begin()));
        if (!intersection.empty()) {
          is_back = false;
          break;
        }
      }
      if (is_back == false) {
        continue;
      }

      // first phase to update diff_value
      int group_index = group_kernels[in_kernel] + diff_value[group_kernels[in_kernel]];
      for (size_t j = 1; j < i; ++j) {
        if (group_kernels[head_kernels[j]] + diff_value[group_kernels[head_kernels[j]]] == group_index) {
          diff_value[group_kernels[head_kernels[j]]] = group_kernels[head_kernels[i]] - group_kernels[head_kernels[j]];
        }
      }
    }
  }

  // second phase to update diff_value
  for (int i = 1; i < group_size; ++i) {
    int group_index = i + diff_value[i];
    std::vector<int> cur_group;
    for (int j = 1; j < group_size; ++j) {
      if (j + diff_value[j] == group_index) {
        cur_group.push_back(j);
      }
    }
    std::set<int> pre_running_indexes;
    for (auto group_num : dependency[i]) {
      pre_running_indexes.insert(group_num + diff_value[group_num]);
    }
    auto it = pre_running_indexes.upper_bound(group_index);
    for (; it != pre_running_indexes.end();) {
      for (int j = 1; j < group_size; ++j) {
        if (j + diff_value[j] == *it) {
          diff_value[j] = group_index - j;
        }
      }
      group_index = *it;
      it = pre_running_indexes.upper_bound(group_index);
    }
    for (auto index : cur_group) {
      diff_value[index] = group_index - index;
    }
  }

  // fetch subgraph
  std::set<int> group_indexs;
  for (size_t i = 1; i < diff_value.size(); ++i) {
    group_indexs.insert(i + diff_value[i]);
  }
  for (auto &group_index : group_indexs) {
    std::vector<kernel::LiteKernel *> sub_kernels;
    // for (auto &kernel : old_kernels) {
    //   if (group_kernels[kernel] + diff_value[group_kernels[kernel]] == group_index) {
    //     sub_kernels.emplace_back(kernel);
    //   }
    // }
    std::copy_if(old_kernels.begin(), old_kernels.end(), std::back_inserter(sub_kernels),
                 [&](kernel::LiteKernel *kernel) {
                   return group_kernels[kernel] + diff_value[group_kernels[kernel]] == group_index;
                 });
    auto cur_sub_graph_type = this->GetKernelSubGraphType(sub_kernels[0]);
    auto subgraph = CreateSubGraphKernel(sub_kernels, cur_sub_graph_type);
    if (subgraph == nullptr) {
      MS_LOG(ERROR) << "Create SubGraphKernel failed";
      return RET_ERROR;
    }
    kernels_->emplace_back(subgraph);
  }
  return RET_OK;
}

kernel::SubGraphKernel *Scheduler::CreateSubGraphKernel(const std::vector<kernel::LiteKernel *> &kernels,
                                                        kernel::SubGraphType type) {
  if (type == kernel::kApuSubGraph || type == kernel::kNpuSubGraph) {
    return nullptr;
  }
  std::vector<Tensor *> input_tensors = kernel::LiteKernelUtil::SubgraphInputTensors(kernels, graph_inputs_);
  std::vector<Tensor *> output_tensors = kernel::LiteKernelUtil::SubgraphOutputTensors(kernels, graph_outputs_);
  std::vector<kernel::LiteKernel *> input_kernels =
    kernel::LiteKernelUtil::SubgraphInputKernels(kernels, graph_inputs_);
  std::vector<kernel::LiteKernel *> output_kernels =
    kernel::LiteKernelUtil::SubgraphOutputKernels(kernels, graph_outputs_);
  if (type == kernel::kGpuSubGraph) {
#if SUPPORT_GPU
    auto sub_kernel =
      new kernel::SubGraphOpenCLKernel(input_tensors, output_tensors, input_kernels, output_kernels, kernels, context_);
    return sub_kernel;
#else
    return nullptr;
#endif
  }
  if (type == kernel::kCpuFP16SubGraph) {
    auto sub_kernel =
      new kernel::CpuFp16SubGraph(input_tensors, output_tensors, input_kernels, output_kernels, kernels, context_);
    return sub_kernel;
  }
  if (type == kernel::kCpuFP32SubGraph) {
    auto sub_kernel =
      new kernel::CpuFp32SubGraph(input_tensors, output_tensors, input_kernels, output_kernels, kernels, context_);
    return sub_kernel;
  }
  return nullptr;
}

kernel::LiteKernel *Scheduler::ScheduleNode(const std::vector<Tensor *> &in_tensors,
                                            const std::vector<Tensor *> &out_tensors,
                                            const mindspore::lite::PrimitiveC *primitive, const Model::Node *node) {
  MS_ASSERT(primitive != nullptr);
  TypeId data_type = GetFirstFp32Fp16OrInt8Type(in_tensors);
  kernel::KernelKey desc{kCPU, data_type, static_cast<schema::PrimitiveType>(primitive->Type())};
#if SUPPORT_GPU
  if (context_->IsGpuEnabled()) {
    kernel::KernelKey gpu_desc{kGPU, desc.data_type, desc.type};
    auto *kernel = KernelRegistry::GetInstance()->GetKernel(in_tensors, out_tensors, primitive, context_, gpu_desc);
    if (kernel != nullptr) {
      MS_LOG(DEBUG) << "Get gpu op success: " << schema::EnumNamePrimitiveType(gpu_desc.type) << " " << node->name_;
      return kernel;
    } else {
      MS_LOG(DEBUG) << "Get gpu op failed, scheduler to cpu: " << schema::EnumNamePrimitiveType(gpu_desc.type) << " "
                    << node->name_;
    }
  }
#endif
  if (mindspore::lite::IsSupportFloat16() &&
      ((context_->IsCpuFloat16Enabled() && data_type == kNumberTypeFloat32) || data_type == kNumberTypeFloat16)) {
    kernel::KernelKey fp16_cpu_desc{desc.arch, kNumberTypeFloat16, desc.type};
    auto *kernel =
      KernelRegistry::GetInstance()->GetKernel(in_tensors, out_tensors, primitive, context_, fp16_cpu_desc);
    if (kernel != nullptr) {
      MS_LOG(DEBUG) << "Get fp16 op success: " << schema::EnumNamePrimitiveType(fp16_cpu_desc.type) << " "
                    << node->name_;
      return kernel;
    }
  }
  if (data_type == kNumberTypeFloat16) {
    MS_LOG(DEBUG) << "Get fp16 op failed, back to fp32 op.";
    desc.data_type = kNumberTypeFloat32;
  }
  auto *kernel = KernelRegistry::GetInstance()->GetKernel(in_tensors, out_tensors, primitive, context_, desc);
  if (kernel != nullptr) {
    return kernel;
  }
  return nullptr;
}

TypeId Scheduler::GetFirstFp32Fp16OrInt8Type(const std::vector<Tensor *> &in_tensors) {
  for (const auto &tensor : in_tensors) {
    auto dtype = tensor->data_type();
    if (dtype == kObjectTypeString) {
      return kNumberTypeFloat32;
    }
    if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeFloat16 || dtype == kNumberTypeInt8 ||
        dtype == kNumberTypeInt32 || dtype == kNumberTypeBool) {
      return dtype;
    }
  }
  MS_ASSERT(!in_tensors.empty());
  return in_tensors[0]->data_type();
}

void Scheduler::SetKernelTensorDataType(kernel::LiteKernel *kernel) {
  if (kernel->desc().arch != kernel::KERNEL_ARCH::kCPU) {
    return;
  }
  if (kernel->desc().data_type == kNumberTypeFloat16) {
    for (auto tensor : kernel->out_tensors()) {
      if (tensor->data_type() == kNumberTypeFloat32) {
        tensor->set_data_type(kNumberTypeFloat16);
      }
    }
  } else if (kernel->desc().data_type == kNumberTypeFloat32) {
    for (auto tensor : kernel->in_tensors()) {
      if (!tensor->IsConst() && tensor->data_type() == kNumberTypeFloat16) {
        tensor->set_data_type(kNumberTypeFloat32);
      }
    }
    for (auto tensor : kernel->out_tensors()) {
      if (tensor->data_type() == kNumberTypeFloat16) {
        tensor->set_data_type(kNumberTypeFloat32);
      }
    }
  }
}

kernel::SubGraphType Scheduler::GetKernelSubGraphType(kernel::LiteKernel *kernel) {
  if (kernel == nullptr) {
    return kernel::kNotSubGraph;
  }
  auto desc = kernel->desc();
  if (desc.arch == kernel::KERNEL_ARCH::kGPU) {
    return kernel::kGpuSubGraph;
  } else if (desc.arch == kernel::KERNEL_ARCH::kNPU) {
    return kernel::kNpuSubGraph;
  } else if (desc.arch == kernel::KERNEL_ARCH::kAPU) {
    return kernel::kApuSubGraph;
  } else if (desc.arch == kernel::KERNEL_ARCH::kCPU) {
    if (desc.data_type == kNumberTypeFloat16) {
      return kernel::kCpuFP16SubGraph;
    } else if (desc.data_type == kNumberTypeFloat32 || desc.data_type == kNumberTypeInt8 ||
               desc.data_type == kNumberTypeInt32 || desc.data_type == kNumberTypeBool ||
               desc.data_type == kNumberTypeUInt8) {
      return kernel::kCpuFP32SubGraph;
    }
  }
  return kernel::kNotSubGraph;
}
}  // namespace mindspore::lite
