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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_PARALLEL_LITE_ACTOR_H_
#define MINDSPORE_LITE_SRC_RUNTIME_PARALLEL_LITE_ACTOR_H_
#include <vector>
#include <memory>
#include <string>
#include <unordered_map>
#include <set>
#include <utility>
#include "actor/op_actor.h"
#include "src/runtime/kernel_exec.h"
#include "actor/actor.h"
#include "async/uuid_base.h"
#include "async/future.h"
#include "src/runtime/sub_graph_kernel.h"
#include "src/runtime/cpu_info.h"
#include "src/tensorlist.h"
#include "src/runtime/lite_mindrt.h"

namespace mindspore::lite {
class KernelsActor;
class ParallelLiteActor : public LiteOpActor {
 public:
  explicit ParallelLiteActor(kernel::KernelExec *kernel, lite::InnerContext *ctx) : LiteOpActor(kernel, ctx) {}
  ~ParallelLiteActor() override;
  void RunOpData(OpData<lite::Tensor> *input_data, mindspore::OpContext<lite::Tensor> *context = nullptr) override;
  int PostInit() override;
  mindspore::OpContext<lite::Tensor> *OpContext() const { return op_context_; }
  inline void SetOpContext(mindspore::OpContext<lite::Tensor> *op_context) { op_context_ = op_context; }
  void AddKernelsActor(KernelsActor *kernels_actor) { kernels_actors_.emplace_back(kernels_actor); }
  void SetBeginReadlyIndexs(const std::vector<size_t> &readly_indexs) { begin_readly_indexs_ = readly_indexs; }
  void AddOutputDataCount();
  int KernelActorInit();
  std::vector<ParallelBase *> begin_readly_tasks_;
  std::vector<KernelsActor *> kernels_actors_;

 private:
  void DelKernelsActors();

 private:
  mindspore::OpContext<lite::Tensor> *op_context_ = nullptr;
  std::vector<size_t> begin_readly_indexs_{};
  std::atomic<int> output_data_count_ = 0;
  bool finish_ = true;
};

class KernelsActor : public ParallelBase {
 public:
  explicit KernelsActor(ParallelLiteActor *parallel_lite_actor, const std::vector<kernel::KernelExec *> &nodes)
      : parallel_lite_actor_(parallel_lite_actor), nodes_(nodes) {}
  ~KernelsActor() = default;
  void Run(std::vector<ParallelBase *> *next_kernels) override;
  void AddOutputDataArrows(DataArrowPtr data_arrow) { output_data_arrows_.push_back(data_arrow); }
  void AddOutputData(OpDataPtr<Tensor> data) { outputs_data_.push_back(data); }
  void AddResultsIndex(size_t result) { results_index_.push_back(result); }
  void SetInActorIndexs(const std::vector<size_t> &in_indexs) {
    in_actors_indexs_ = in_indexs;
    if (in_indexs.size() <= 1) {
      in_actors_num_ = 0;
      is_single_in_ = true;
    } else {
      in_actors_num_ = in_indexs.size() - 1;
      is_single_in_ = false;
    }
  }
  void SetActorMgr(std::shared_ptr<ActorMgr> actor_mgr) { actor_mgr_ = actor_mgr; }
  std::shared_ptr<ActorMgr> GetActorMgr() { return actor_mgr_; }
  void SetOutActorIndexs(const std::vector<size_t> &out_indexs) { out_actors_indexs_ = out_indexs; }
  bool GetReady() {
    if (is_single_in_) {
      return true;
    } else if (ready_.fetch_add(1) == in_actors_num_) {
      ready_ = 0;
      return true;
    }
    return false;
  }
  inline void ClearReady() { ready_ = 0; }
  void SetIsSignleIn(bool flag) { is_single_in_ = flag; }
  void SetHaveOutput(bool flag) { have_output_ = true; }
  std::vector<size_t> out_actors_indexs_{};
  bool is_single_in_ = false;
  std::vector<KernelsActor *> readly_tasks_;
  std::vector<size_t> readly_kernel_acotrs_;
  std::vector<KernelsActor *> no_readly_tasks_;
  std::vector<size_t> no_readly_kernel_acotrs_;
  std::shared_ptr<ActorMgr> actor_mgr_;

 private:
  // The op data.
  ParallelLiteActor *parallel_lite_actor_ = nullptr;
  std::vector<kernel::KernelExec *> nodes_{};

  std::vector<size_t> in_actors_indexs_{};

  std::vector<size_t> results_index_{};
  std::vector<DataArrowPtr> output_data_arrows_;
  std::vector<OpDataPtr<Tensor>> outputs_data_{};

  std::atomic<int> ready_ = 0;  // This flag is used to reduce message communication

  int in_actors_num_ = 0;

  bool have_output_ = false;
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_PARALLEL_LITE_ACTOR_H_
