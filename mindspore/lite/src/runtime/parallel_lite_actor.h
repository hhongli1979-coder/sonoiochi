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
  ~ParallelLiteActor() override {}
  void RunOpData(OpData<lite::Tensor> *input_data, mindspore::OpContext<lite::Tensor> *context = nullptr) override;
  int PostInit() override;
  mindspore::OpContext<lite::Tensor> *OpContext() const { return op_context_; }
  void SetOpContext(mindspore::OpContext<lite::Tensor> *op_context) { op_context_ = op_context; }
  int KernelActorInit();
  inline std::shared_ptr<KernelsActor> &GetKernelActorFromIndex(int index) { return kernels_actors_[index]; }
  void AddOutputDataCount();

 private:
  std::vector<std::shared_ptr<KernelsActor>> kernels_actors_;
  mindspore::OpContext<lite::Tensor> *op_context_ = nullptr;
  std::atomic<int> output_data_count_ = 0;
  bool finish_ = true;
};

class KernelsActor : public ActorBase {
 public:
  explicit KernelsActor(ParallelLiteActor *parallel_lite_actor, const std::string &op_name, kernel::KernelExec *kernel)
      : ActorBase(op_name), parallel_lite_actor_(parallel_lite_actor), kernel_(kernel) {}
  ~KernelsActor() override = default;
  void Run();
  KernelsActor *Run(const KernelCallBack &before, const KernelCallBack &after,
                    mindspore::OpContext<lite::Tensor> *context);

  void AddOutputDataArrows(DataArrowPtr data_arrow) { output_data_arrows_.push_back(data_arrow); }
  void AddOutputData(OpDataPtr<Tensor> data) { outputs_data_.push_back(data); }
  void AddResultsIndex(size_t result) { results_index_.push_back(result); }
  void SetHaveOutput(bool flag) { have_output_ = true; }
  std::unique_ptr<MessageBase> messages_;

 private:
  // The op data.
  ParallelLiteActor *parallel_lite_actor_ = nullptr;
  kernel::KernelExec *kernel_ = nullptr;

  std::vector<size_t> results_index_{};
  std::vector<DataArrowPtr> output_data_arrows_{};
  std::vector<OpDataPtr<Tensor>> outputs_data_{};
  bool have_output_ = false;
};

}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_PARALLEL_LITE_ACTOR_H_
