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
  SetOpContext(context);
  auto subgraph_kernel = reinterpret_cast<kernel::SubGraphKernel *>(kernel_);

  auto &ready_kernels = subgraph_kernel->GraphReadyNodes();
  if (ready_kernels.size() == 0) {
    MS_LOG(ERROR) << "get GraphReadyNodes failed, name: " << kernel_->name();
    context->SetFailed(RET_ERROR);
    return;
  }
  if ((ready_kernels[0]->GetKernelActorIndex() < 0) || (kernels_actors_.size() < subgraph_kernel->nodes().size())) {
    if (KernelActorInit() != RET_OK) {
      MS_LOG(ERROR) << "KernelActorInit failed, name: " << kernel_->name();
      context->SetFailed(RET_ERROR);
      return;
    }
    ready_kernels = subgraph_kernel->GraphReadyNodes();
  }
  if (ready_kernels[0]->GetKernelActorIndex() < 0) {
    MS_LOG(ERROR) << "GetKernelActorIndex failed, name: " << kernel_->name();
    context->SetFailed(RET_ERROR);
    return;
  }
  if (!finish_) {
    // It is uniformly cleared to prevent the residual count caused by the failure of the last run from affecting this
    // run
    for (auto &kernel : subgraph_kernel->nodes()) {
      kernel->ClearReady();
    }
  }
  finish_ = false;
  output_data_count_ = 0;
  for (size_t i = 1; i < ready_kernels.size(); i++) {
    Async(kernels_actors_[ready_kernels[i]->GetKernelActorIndex()], get_actor_mgr(),
          &mindspore::lite::KernelsActor::Run);
  }
  kernels_actors_[ready_kernels[0]->GetKernelActorIndex()]->Run();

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

template <typename T>
std::unique_ptr<MessageBase> NewMessage(void (T::*method)()) {
  std::function<void(ActorBase *)> handler = [method](ActorBase *actor) {
    MINDRT_ASSERT(actor != nullptr);
    T *t = static_cast<T *>(actor);
    MINDRT_ASSERT(t != nullptr);
    (t->*method)();
  };
  auto msg = std::unique_ptr<MessageBase>(new (std::nothrow) MessageAsync(std::move(handler)));
  MINDRT_OOM_EXIT(msg);
  return msg;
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
  auto ret = subgraph_kernel->UpdateGraphInformation();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "UpdateGraphReadyNodes failed.";
    return ret;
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
  kernels_actors_.clear();
  for (auto &kernel : subgraph_kernel->nodes()) {
    if (kernel->subgraph_type() != kernel::kNotSubGraph) {
      MS_LOG(ERROR) << "all nodes in should be kernel";
      ret = RET_ERROR;
      break;
    }
    auto kernels_actor = std::make_shared<KernelsActor>(this, kernel->name(), kernel);
    if (kernels_actor == nullptr) {
      MS_LOG(ERROR) << "new kernels_actor failed.";
      ret = RET_ERROR;
      break;
    }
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
    auto mailbox = std::make_unique<SingleMailBox>();
    if (mailbox == nullptr) {
      MS_LOG(ERROR) << "new SingleMailBox failed.";
      ret = RET_ERROR;
      break;
    }
    // get_actor_mgr()
    // ActorMgr 无法直接管理SingleMailBox，是否添加进去，还是创建新的ActorMgr
    // AID ActorMgr::Spawn(const ActorReference &actor, bool shareThread) {
    kernels_actor->Spawn(kernels_actor, std::move(mailbox));

    kernels_actor->set_thread_pool(thread_pool);
    kernels_actor->set_actor_mgr(get_actor_mgr());
    kernels_actors_.push_back(kernels_actor);
    kernel->SetKernelActorIndex(kernels_actors_.size() - 1);
  }
  if (ret != RET_OK) {
    for (auto &kernel : subgraph_kernel->nodes()) {
      kernel->SetKernelActorIndex(-1);
    }
  }
  return ret;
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

KernelsActor *KernelsActor::Run(const KernelCallBack &before, const KernelCallBack &after,
                                mindspore::OpContext<lite::Tensor> *context) {
  MS_ASSERT(kernel_ != nullptr);
  auto ret = kernel_->Execute(before, after);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "run kernel failed, name: " << kernel_->name();
    context->SetFailed(ret);
    return nullptr;
  }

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
  KernelsActor *return_kernel_actor = nullptr;
  bool find = false;
  for (auto &kernel : kernel_->out_kernels()) {
    if (kernel->IncCheckReady()) {
      auto kernel_actor_index = kernel->GetKernelActorIndex();
      if (kernel_actor_index < 0) {
        MS_LOG(ERROR) << "kernel actor index invalid, name: " << kernel_->name();
        context->SetFailed(RET_ERROR);
        return nullptr;
      }
      if (find) {
        Async(parallel_lite_actor_->GetKernelActorFromIndex(kernel_actor_index), get_actor_mgr(),
              &mindspore::lite::KernelsActor::Run);
      } else {
        return_kernel_actor = parallel_lite_actor_->GetKernelActorFromIndex(kernel_actor_index).get();
        find = true;
      }
    }
  }
  return return_kernel_actor;
}

void KernelsActor::Run() {
  mindspore::OpContext<lite::Tensor> *context = parallel_lite_actor_->OpContext();
  const KernelCallBack *before = reinterpret_cast<const KernelCallBack *>(context->kernel_call_back_before_);
  const KernelCallBack *after = reinterpret_cast<const KernelCallBack *>(context->kernel_call_back_after_);
  KernelsActor *kernel_actor = this;
  do {
    kernel_actor = kernel_actor->Run(*before, *after, context);
  } while (kernel_actor != nullptr);
}

}  // namespace mindspore::lite
