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

#include "src/runtime/parallel_lite_actor.h"
#include <utility>
#include <algorithm>
#include <map>
#include "src/runtime/lite_mindrt.h"
#include "mindrt/include/mindrt.hpp"
#include "src/runtime/kernel_exec_util.h"
#include "src/common/tensor_util.h"
#include "src/common/common.h"
#include "src/runtime/inner_allocator.h"
#include "src/runtime/kernel/cpu/base/partial_fusion.h"

namespace mindspore::lite {
namespace {
int ResetInvalidShapeTensor(std::vector<lite::Tensor *> *inputs, std::vector<lite::Tensor *> *malloc_tensors) {
  bool invalid_inputs = false;
  for (auto &input : *inputs) {
    auto shape = input->shape();
    if (shape.size() == 0) {
      invalid_inputs = true;
      break;
    }
    bool invalid_shape = false;
    for (size_t i = 0; i < shape.size(); i++) {
      if (shape[i] <= 0) {
        shape[i] = 1;
        invalid_shape = true;
      }
    }
    if (invalid_shape) {
      Tensor *tensor = new (std::nothrow) Tensor;
      if (tensor == nullptr) {
        MS_LOG(INFO) << "new Tensor failed.";
        for (auto &dat : *malloc_tensors) {
          delete dat;
        }
        malloc_tensors->clear();
        return RET_MEMORY_FAILED;
      }
      tensor->set_shape(shape);
      tensor->set_data_type(input->data_type());
      malloc_tensors->push_back(tensor);
      input = tensor;
    }
  }
  if (invalid_inputs) {
    for (auto &dat : *malloc_tensors) {
      delete dat;
    }
    malloc_tensors->clear();
    MS_LOG(INFO) << "invalid tensor inputs.";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int KernelExecInferShape(const kernel::KernelExec &node, std::vector<lite::Tensor *> *outputs,
                         const std::vector<lite::Tensor *> &inputs = {}) {
  auto parameter = node.op_parameter();
  if (parameter == nullptr) {
    MS_LOG(INFO) << "op parameter is nullptr.";
    return RET_NULL_PTR;
  }
  std::vector<lite::Tensor *> temp_inputs(inputs.begin(), inputs.end());
  std::vector<lite::Tensor *> malloc_inputs;
  if (temp_inputs.size() == 0) {
    temp_inputs = node.in_tensors();
  }
  int res = ResetInvalidShapeTensor(&temp_inputs, &malloc_inputs);
  if (res != RET_OK) {
    MS_LOG(INFO) << "ResetInvalidShapeTensor failed.";
    return res;
  }
  auto origin_outputs = node.out_tensors();
  for (size_t i = 0; i < origin_outputs.size(); i++) {
    Tensor *tensor = new (std::nothrow) Tensor;
    if (tensor == nullptr) {
      MS_LOG(INFO) << "new Tensor failed.";
      for (auto &input : malloc_inputs) {
        delete input;
      }
      for (auto &output : *outputs) {
        delete output;
      }
      outputs->clear();
      return RET_MEMORY_FAILED;
    }
    outputs->push_back(tensor);
  }
  res = KernelInferShape(temp_inputs, *outputs, parameter);
  for (auto &input : malloc_inputs) {
    delete input;
  }
  if (res != RET_OK) {
    MS_LOG(INFO) << "KernelInferShape failed.";
    for (auto &output : *outputs) {
      delete output;
    }
    outputs->clear();
  }
  return res;
}

int64_t CalKernelExecCost(const kernel::KernelExec &node, const std::vector<lite::Tensor *> &inputs) {
  static const std::set<schema::PrimitiveType> cal_use_output_lists = {
    schema::PrimitiveType_Sqrt,    schema::PrimitiveType_Stack,           schema::PrimitiveType_StridedSlice,
    schema::PrimitiveType_BiasAdd, schema::PrimitiveType_Gather,          schema::PrimitiveType_Fill,
    schema::PrimitiveType_Cast,    schema::PrimitiveType_LayerNormFusion, schema::PrimitiveType_OneHot};
  static const std::set<schema::PrimitiveType> cal_use_input_lists = {schema::PrimitiveType_ReduceFusion};
  static const std::set<schema::PrimitiveType> cal_const_lists = {
    schema::PrimitiveType_ExpandDims, schema::PrimitiveType_Squeeze, schema::PrimitiveType_Unsqueeze,
    schema::PrimitiveType_Flatten, schema::PrimitiveType_Reshape};
  auto node_type = node.type();
  if (cal_use_output_lists.find(node_type) != cal_use_output_lists.end()) {
    std::vector<lite::Tensor *> outputs;
    if (KernelExecInferShape(node, &outputs, inputs) != RET_OK) {
      return -1;
    }
    size_t res = outputs.front()->Size();
    for (auto &output : outputs) {
      delete output;
    }
    return res;
  } else if (cal_const_lists.find(node_type) != cal_const_lists.end()) {
    return 1;
  } else if (cal_use_input_lists.find(node_type) != cal_use_input_lists.end()) {
    return inputs.front()->Size();
  }
  return -1;
}

void SetThreadLimitByCals(const std::map<schema::PrimitiveType, std::vector<std::pair<int, int64_t>>> &cals,
                          const std::vector<std::shared_ptr<KernelsActor>> &kernels_actors, size_t thread_num) {
  for (auto it : cals) {
    if (it.second.size() > thread_num) {
      int64_t cal_sum =
        std::accumulate(it.second.begin(), it.second.end(), 0,
                        [](int64_t sum, const std::pair<int, int64_t> &pair) { return sum + pair.second; });
      MS_ASSERT(cal_sum > 0);
      for (size_t i = 0; i < it.second.size() - thread_num; i++) {
        MS_ASSERT(it.second[i].second > 0);
        auto thread_limit = ceil((static_cast<float>(it.second[i].second) / cal_sum) * thread_num);
        auto node = kernels_actors[it.second[i].first]->GetNodes().front();
        MS_ASSERT(thread_limit > 0);
        node->op_parameter()->thread_num_ = MSMIN(node->op_parameter()->thread_num_, thread_limit);
      }
    }
  }
}
}  // namespace

void ParallelLiteActor::RunOpData(OpData<lite::Tensor> *inputs, mindspore::OpContext<lite::Tensor> *context) {
  auto op_uuid = context->sequential_num_;
  input_op_datas_[op_uuid].push_back(inputs);
  inputs_data_[inputs->index_] = inputs->data_;
  if (input_op_datas_[op_uuid].size() < kernel_->in_tensors().size()) {
    return;
  }
  InitInputData();
  SetOpContext(context);
  auto subgraph_kernel = reinterpret_cast<kernel::SubGraphKernel *>(kernel_);
  if (MS_UNLIKELY(subgraph_kernel->GetGraphChanged())) {
    if (PostInit() != RET_OK) {
      MS_LOG(ERROR) << "KernelActorInit failed, name: " << kernel_->name();
      context->SetFailed(RET_ERROR);
      return;
    }
  }
  if (MS_UNLIKELY(!finish_)) {
    // It is uniformly cleared to prevent the residual count caused by the failure of the last run from affecting this
    // run
    for (auto &kernels_actor : kernels_actors_) {
      kernels_actor->ClearReady();
    }
  }
  finish_ = false;
  output_data_count_ = 0;

  for (size_t i = 0; i < begin_readly_indexs_.size(); i++) {
    Async(kernels_actors_[begin_readly_indexs_[i]]->GetAID(), get_actor_mgr(), &mindspore::lite::KernelsActor::Run);
  }
  return;
}

void ParallelLiteActor::AddOutputDataCount() {
  auto last_count = output_data_count_.fetch_add(1);
  if (static_cast<size_t>(last_count + 1) == output_data_arrows_.size()) {
    input_op_datas_.erase(op_context_->sequential_num_);
    output_data_count_ = 0;
    finish_ = true;
  }
}

void ParallelLiteActor::DelKernelsActors() {
  MS_LOG(INFO) << "start del KernelsActors.";
  for (const auto &actor : kernels_actors_) {
    mindspore::Terminate(actor->GetAID(), get_actor_mgr());
  }
  kernels_actors_.clear();
  MS_LOG(INFO) << "end del KernelsActors.";
}

ParallelLiteActor::~ParallelLiteActor() { DelKernelsActors(); }

int ParallelLiteActor::ThreadNumOptInParallel() {
  auto thread_num = ctx_->thread_pool()->thread_num();
  if (thread_num <= 0) {
    MS_LOG(ERROR) << "thread_num invalid.";
    return RET_ERROR;
  }
  if (begin_readly_indexs_.size() > thread_num) {
    std::vector<size_t> cal_indexs(begin_readly_indexs_.begin(), begin_readly_indexs_.end());
    std::map<schema::PrimitiveType, std::vector<std::pair<int, int64_t>>> cals;
    for (auto index : cal_indexs) {
      auto node = kernels_actors_[index]->GetNodes().front();
      auto inputs = node->in_tensors();
      std::vector<lite::Tensor *> malloc_tensors;
      if (ResetInvalidShapeTensor(&inputs, &malloc_tensors) != RET_OK) {
        continue;
      }
      auto cal_data = CalKernelExecCost(*node, inputs);
      if (cal_data > 0) {
        cals[node->type()].push_back(std::make_pair(index, cal_data));
      }
      for (auto &tensor : malloc_tensors) {
        delete tensor;
      }
    }
    SetThreadLimitByCals(cals, kernels_actors_, thread_num);
  }
  for (auto &actor : kernels_actors_) {
    auto output_indexs = actor->GetOutActorIndexs();
    if (output_indexs.size() <= thread_num) {
      continue;
    }
    std::vector<size_t> cal_indexs;
    for (auto index : output_indexs) {
      if (kernels_actors_[index]->GetInActorIndexs().size() == 1) {
        cal_indexs.push_back(index);
      }
    }
    if (cal_indexs.size() <= thread_num) {
      continue;
    }
    auto nodes = actor->GetNodes();
    auto back_node = nodes[nodes.size() - 1];
    std::vector<lite::Tensor *> outputs;
    if (KernelExecInferShape(*back_node, &outputs) != RET_OK) {
      continue;
    }
    auto origin_outputs = back_node->out_tensors();
    std::map<schema::PrimitiveType, std::vector<std::pair<int, int64_t>>> cals;
    for (auto index : cal_indexs) {
      auto node = kernels_actors_[index]->GetNodes().front();
      auto ins = node->in_tensors();
      for (auto &in : ins) {
        for (size_t j = 0; j < origin_outputs.size(); j++) {
          if (origin_outputs[j] == in) {
            in = outputs[j];
          }
        }
      }
      auto cal_data = CalKernelExecCost(*node, ins);
      if (cal_data > 0) {
        cals[node->type()].push_back(std::make_pair(index, cal_data));
      }
    }
    for (auto &output : outputs) {
      delete output;
    }
    SetThreadLimitByCals(cals, kernels_actors_, thread_num);
  }
  return RET_OK;
}

int ParallelLiteActor::KernelActorInit() {
  if (results_tensor_index_.size() != results_index_.size()) {
    MS_LOG(ERROR) << "results_tensor_index_ size " << results_tensor_index_.size()
                  << " not equal to results_index_ size" << results_index_.size();
    return RET_ERROR;
  }
  size_t max_tensor_index = kernel_->out_tensors().size();
  MS_ASSERT(std::find_if(results_tensor_index_.begin(), results_tensor_index_.end(),
                         [max_tensor_index](const int index) { return index >= max_tensor_index; }) ==
            results_tensor_index_.end());

  auto subgraph_kernel = reinterpret_cast<kernel::SubGraphKernel *>(kernel_);
  kernel::KernelsArray split_kernels;
  auto ret = subgraph_kernel->SubGraphSplitByOperator(&split_kernels);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "SubGraphSplitByOperator failed.";
    return ret;
  }
  subgraph_kernel->SetGraphChanged(false);
  size_t units_size = split_kernels.units.size();
  if (units_size == 0) {
    MS_LOG(ERROR) << "split_kernels size is 0.";
    return RET_ERROR;
  }

  if (output_data_arrows_.size() == 0) {
    MS_LOG(ERROR) << "output_data_arrows_ size is 0.";
    return RET_ERROR;
  }
  std::vector<lite::Tensor *> graph_output_tensor;
  for (size_t i = 0; i < output_data_arrows_.size(); i++) {
    auto &arrow = output_data_arrows_[i];
    if (static_cast<size_t>(arrow->from_output_index_) >= max_tensor_index) {
      MS_LOG(ERROR) << "arrow->from_output_index_ " << arrow->from_output_index_ << " greater than tensor maximum "
                    << max_tensor_index;
      return RET_ERROR;
    }
    graph_output_tensor.push_back(kernel_->out_tensors().at(arrow->from_output_index_));
  }
  auto thread_pool = reinterpret_cast<ActorThreadPool *>(ctx_->thread_pool());
  size_t graph_output_size = graph_output_tensor.size();

  int kernels_actor_num = 0;
  DelKernelsActors();
  std::string kernels_actor_name = "_" + std::to_string(split_kernels.units.size()) + "_" + GetAID().Name();
  for (auto &unit : split_kernels.units) {
    if (unit.kernels.size() == 0) {
      MS_LOG(ERROR) << "kernels size is 0.";
      ret = RET_ERROR;
      break;
    }
    auto kernels_actor = std::make_shared<KernelsActor>(
      this, std::to_string(kernels_actor_num++) + kernels_actor_name + unit.kernels.front()->name(), unit.kernels);
    if (kernels_actor == nullptr) {
      MS_LOG(ERROR) << "new kernels_actor failed.";
      ret = RET_ERROR;
      break;
    }
    for (auto &kernel : unit.kernels) {
      for (auto &tensor : kernel->out_tensors()) {
        for (size_t i = 0; i < graph_output_size; i++) {
          if (graph_output_tensor[i] == tensor) {
            kernels_actor->SetHaveOutput(true);
            kernels_actor->AddOutputDataArrows(output_data_arrows_[i]);
            kernels_actor->AddOutputData(outputs_data_[i]);
            for (size_t j = 0; j < results_tensor_index_.size(); j++) {
              if (results_tensor_index_[j] == static_cast<size_t>(output_data_arrows_[i]->from_output_index_)) {
                kernels_actor->AddResultsIndex(results_index_[j]);
              }
            }
          }
        }
      }
    }
    kernels_actor->SetInActorIndexs(unit.input_indexs);
    kernels_actor->SetOutActorIndexs(unit.output_indexs);
    kernels_actor->SetIsSignleIn(unit.input_indexs.size() <= 1);
    kernels_actor->set_thread_pool(thread_pool);
    kernels_actor->set_actor_mgr(get_actor_mgr());
    this->AddKernelsActor(kernels_actor);
    (void)mindspore::Spawn(kernels_actor);
  }
  if (ret != RET_OK) {
    kernels_actors_.clear();
    this->SetBeginReadlyIndexs({});
    MS_LOG(ERROR) << "KernelActorInit failed.";
    return ret;
  }
  this->SetBeginReadlyIndexs(split_kernels.graph_input);
  return ThreadNumOptInParallel();
}

int ParallelLiteActor::PostInit() {
  auto ret = PrepareOutputData();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "run PrepareOutputData failed, name: " << kernel_->name();
    return ret;
  }
  ret = KernelActorInit();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "run KernelActorInit failed, name: " << kernel_->name();
    return ret;
  }
  return RET_OK;
}

void ParallelLiteActor::CheckReadyActors(const std::vector<size_t> &indices) {
  for (size_t i = 0; i < indices.size(); i++) {
    if (kernels_actors_[indices[i]]->GetReady()) {
      Async(kernels_actors_[indices[i]]->GetAID(), get_actor_mgr(), &mindspore::lite::KernelsActor::Run);
    }
  }
}

void KernelsActor::Run() {
  mindspore::OpContext<lite::Tensor> *context = parallel_lite_actor_->OpContext();
  const KernelCallBack &before = *reinterpret_cast<const KernelCallBack *>(context->kernel_call_back_before_);
  const KernelCallBack &after = *reinterpret_cast<const KernelCallBack *>(context->kernel_call_back_after_);

  for (auto *kernel : nodes_) {
    MS_ASSERT(kernel != nullptr);
    auto ret = kernel->Execute(before, after);
    if (MS_UNLIKELY(ret != RET_OK)) {
      MS_LOG(ERROR) << "run kernel failed, name: " << kernel->name();
      context->SetFailed(ret);
      return;
    }
  }
  parallel_lite_actor_->CheckReadyActors(out_actors_indexs_);

  if (have_output_) {
    auto output_size = output_data_arrows_.size();
    for (size_t i = 0; i < output_size; ++i) {
      auto data = outputs_data_[i];
      Async(output_data_arrows_[i]->to_op_id_, get_actor_mgr(), &mindspore::OpActor<Tensor>::RunOpData, data.get(),
            context);
      parallel_lite_actor_->AddOutputDataCount();
    }
    for (auto index : results_index_) {
      context->SetResult(index, RET_OK);
    }
  }
}
}  // namespace mindspore::lite
