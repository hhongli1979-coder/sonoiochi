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
#include "src/runtime/lite_mindrt.h"
#include "mindrt/include/mindrt.hpp"
#include "src/runtime/kernel_exec_util.h"
#include "src/common/tensor_util.h"
#include "src/common/common.h"
#include "src/runtime/inner_allocator.h"
#include "src/runtime/kernel/cpu/base/partial_fusion.h"

namespace mindspore::lite {
void ParallelLiteActor::RunOpData(OpData<lite::Tensor> *inputs, mindspore::OpContext<lite::Tensor> *context) {
  auto op_uuid = context->sequential_num_;
  input_op_datas_[op_uuid].push_back(inputs);
  inputs_data_[inputs->index_] = inputs->data_;
  if (input_op_datas_[op_uuid].size() < kernel_->in_tensors().size()) {
    return;
  }
  InitInputData();

  for (auto &kernels_actor : kernels_actors_) {
    kernels_actor->ClearReady();  //在该设置汇总，在这里统一清除，是为了防止ready重复进入。改设计后，不需要如此
  }
  SetOpContext(context);
  ActorThreadPool *pool = reinterpret_cast<ActorThreadPool *>(ctx_->thread_pool());
  for (size_t i = 1; i < begin_readly_indexs_.size(); i++) {
    pool->PushActorToQueue(kernels_actors_[begin_readly_indexs_[i]].get());
  }
  kernels_actors_[begin_readly_indexs_[0]].get()->Run();

  return;
}
void ParallelLiteActor::AddResultCount() {
  auto last_count = results_count.fetch_add(1);
  if (static_cast<size_t>(last_count + 1) == results_index_.size()) {
    input_op_datas_.erase(op_context_->sequential_num_);
  }
}
int ParallelLiteActor::PostInit() {
  auto ret = PrepareOutputData();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "run PrepareOutputData failed, name: " << kernel_->name();
    return ret;
  }
  {
    if (results_tensor_index_.size() != results_index_.size()) {
      MS_LOG(ERROR) << "results_tensor_index_ size " << results_tensor_index_.size()
                    << " not equal to results_index_ size" << results_index_.size();
      return RET_ERROR;
    }
    size_t max_tensor_index = kernel_->out_tensors().size();
    for (auto &index : this->results_tensor_index_) {
      if (index >= max_tensor_index) {
        MS_LOG(ERROR) << "results_tensor_index_ " << index << " greater than tensor maximum " << max_tensor_index;
        return RET_ERROR;
      }
    }
    if (kernel_->subgraph_type() != kernel::SubGraphType::kCpuFP16SubGraph &&
        kernel_->subgraph_type() != kernel::SubGraphType::kCpuFP32SubGraph) {
      MS_LOG(ERROR) << "ParallelLiteActor only supported subgraph keil.";
      return RET_ERROR;
    }

    auto subgraph_kernel = reinterpret_cast<kernel::SubGraphKernel *>(kernel_);
    kernel::KernelsArray split_kernels;
    ret = subgraph_kernel->SubGraphSplitByOperator(&split_kernels);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "SubGraphSplitByOperator failed.";
      return ret;
    }
    size_t units_size = split_kernels.units.size();
    if (units_size == 0) {
      MS_LOG(ERROR) << "split_kernels size is 0.";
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
    for (auto &unit : split_kernels.units) {
      if (unit.kernels.size() == 0) {
        MS_LOG(ERROR) << "kernels size is 0.";
        return RET_ERROR;
      }
      auto kernels_actor = std::make_shared<KernelsActor>(this, unit.kernels.front()->name(), unit.kernels);
      if (kernels_actor == nullptr) {
        MS_LOG(ERROR) << "new kernels_actor failed.";
        return RET_ERROR;
      }
      for (auto &kernel : unit.kernels) {
        for (auto &tensor : kernel->out_tensors()) {
          for (size_t i = 0; i < graph_output_size; i++) {
            if (graph_output_tensor[i] == tensor) {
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
    }
    this->SetBeginReadlyIndexs(split_kernels.graph_input);
  }
  return RET_OK;
}

void ParallelLiteActor::CheckReadyActors(std::vector<size_t> &indexs) {
  ActorThreadPool *pool = reinterpret_cast<ActorThreadPool *>(ctx_->thread_pool());
  for (size_t i = 0; i < indexs.size(); i++) {
    if (kernels_actors_[indexs[i]]->GetReady()) {
      pool->PushActorToQueue(kernels_actors_[indexs[i]].get());
    }
  }
}

void KernelsActor::Run() {
  mindspore::OpContext<lite::Tensor> *context = parallel_lite_actor_->OpContext();
  const KernelCallBack *before = reinterpret_cast<const KernelCallBack *>(context->kernel_call_back_before_);
  const KernelCallBack *after = reinterpret_cast<const KernelCallBack *>(context->kernel_call_back_after_);

  for (auto *kernel : nodes_) {
    MS_ASSERT(kernel != nullptr);
    auto ret = kernel->Execute(*before, *after);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "run kernel failed, name: " << kernel->name();
      context->SetFailed(ret);
      return;
    }
  }
  auto output_size = output_data_arrows_.size();
  for (size_t i = 0; i < output_size; ++i) {
    auto data = outputs_data_[i];
    Async(output_data_arrows_[i]->to_op_id_, get_actor_mgr(), &mindspore::OpActor<Tensor>::RunOpData, data.get(),
          context);
  }
  for (auto index : results_index_) {
    context->SetResult(index, RET_OK);
    parallel_lite_actor_->AddResultCount();
  }
  parallel_lite_actor_->CheckReadyActors(out_actors_indexs_);
}

}  // namespace mindspore::lite
