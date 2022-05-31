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

#include "runtime/graph_scheduler/embedding_cache_scheduler.h"
#include "runtime/graph_scheduler/actor/embedding_cache/embedding_cache_prefetch_actor.h"

#include <string>
#include <memory>

namespace mindspore {
namespace runtime {
void EmbeddingCacheScheduler::Initialize() {
  if (!ps::PSContext::instance()->cache_enable() || !distributed::cluster::ClusterContext::instance()->initialized() ||
      !ps::PSContext::instance()->is_worker()) {
    return;
  }

  // Get or Create device context.
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  std::string device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  uint32_t device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name, device_id});
  MS_EXCEPTION_IF_NULL(device_context);
  device_context->Initialize();

  // Create and initialize EmbeddingCachePrefetchActor.
  embedding_cache_prefetch_actor_ = std::make_shared<EmbeddingCachePrefetchActor>(device_context);
  MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);

  initialized_ = true;
}

void EmbeddingCacheScheduler::ParseBatchIdsNum(const KernelGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  if (!ps::PSContext::instance()->cache_enable() || !distributed::cluster::ClusterContext::instance()->initialized() ||
      !ps::PSContext::instance()->is_worker()) {
    return;
  }

  const auto &kernels = graph->execution_order();
  if (kernels.size() == 0 || common::AnfAlgo::GetCNodeName(kernels.front()) != kInitDatasetQueueOpName) {
    return;
  }

  const CNodePtr &init_data_set_node = kernels.front();
  MS_EXCEPTION_IF_NULL(init_data_set_node);
  if (common::AnfAlgo::IsDynamicShape(kernel_node)) {
    auto shapes = common::AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(init_data_set_node, "max_shapes");
  } else {
    auto shapes = common::AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(init_data_set_node, "shapes");
  }
  auto types = common::AnfAlgo::GetNodeAttr<std::vector<TypePtr>>(init_data_set_node, "types");
  if (shapes.size() != types.size() || shapes.size() == 0 || types.size() == 0) {
    MS_LOG(EXCEPTION) << "Invalid shapes of op[InitDataSetQueue]: shapes size " << shapes.size() << ", types size "
                      << types;
  }

  const TypePtr &id_type = types.front();
  if (id_type != kInt32 && id_type != kInt) {
    MS_LOG(EXCEPTION) << "Emebdding cache mode need input ids with data type[int32 or int], but got["
                      << id_type->ToString() << "]";
  }

  const auto &shape = shapes[0];
  size_t batch_ids_num = LongToSize(std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int64_t>()));
  MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);
  embedding_cache_prefetch_actor_->set_batch_ids_num(batch_ids_num);
}

void EmbeddingCacheScheduler::Schedule() const {
  if (!initialized_ || scheduled_) {
    return;
  }

  MS_LOG(WARNING) << "lzylog begin EmbeddingCacheScheduler::Schedule 1";
  // 1. Initialize embedding cache prefetch actor and build network connection inter process.
  MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);
  embedding_cache_prefetch_actor_->Initialize();
  MS_LOG(WARNING) << "lzylog begin EmbeddingCacheScheduler::Schedule 2";

  // 2. Spawn embedding cache prefetch actor.
  auto actor_manager = ActorMgr::GetActorMgrRef();
  MS_EXCEPTION_IF_NULL(actor_manager);
  // Bind single thread to execute embedding cache prefetch actor.
  (void)actor_manager->Spawn(embedding_cache_prefetch_actor_, false);

  MS_LOG(WARNING) << "lzylog begin EmbeddingCacheScheduler::Schedule 3";
  // 3. Run embedding cache prefetch actor.
  ActorDispatcher::Send(embedding_cache_prefetch_actor_->GetAID(), &EmbeddingCachePrefetchActor::Run);
  MS_LOG(WARNING) << "lzylog begin EmbeddingCacheScheduler::Schedule 4";

  scheduled_ = true;
}

void EmbeddingCacheScheduler::Finalize() {
  if (!initialized_ || finalized_) {
    return;
  }

  MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);
  // Stop the embedding cache prefetch_actor.
  embedding_cache_prefetch_actor_->Finalize();

  initialized_ = false;
  finalized_ = true;
}
}  // namespace runtime
}  // namespace mindspore
