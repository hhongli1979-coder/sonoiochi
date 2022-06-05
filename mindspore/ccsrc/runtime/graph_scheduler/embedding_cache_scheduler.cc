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
#include <string>
#include <memory>
#include "runtime/graph_scheduler/actor/embedding_cache/embedding_cache_prefetch_actor.h"
#include "distributed/embedding_cache/embedding_cache_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace runtime {
namespace {
bool CheckEnableEmbeddingCache() {
  return ps::PSContext::instance()->cache_enable() && distributed::cluster::ClusterContext::instance()->initialized() &&
         ps::PSContext::instance()->is_worker();
}

// Whether device address exist.
bool NodeDeviceAddressExist(const DeviceContext *device_context, const AnfNodePtr &kernel, size_t index) {
  MS_EXCEPTION_IF_NULL(kernel);
  MS_EXCEPTION_IF_NULL(device_context);
  if (AnfAlgo::OutputAddrExist(kernel, index)) {
    const auto &address = AnfAlgo::GetOutputAddr(kernel, index, false);
    MS_EXCEPTION_IF_NULL(address);
    return address->GetDeviceType() == device_context->GetDeviceType();
  }
  return false;
}

}  // namespace

EmbeddingCacheScheduler &EmbeddingCacheScheduler::GetInstance() {
  static EmbeddingCacheScheduler instance{};
  return instance;
}

void EmbeddingCacheScheduler::Initialize() {
  if (!CheckEnableEmbeddingCache()) {
    return;
  }

  // Get or Create device context.
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  std::string device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  uint32_t device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device_context_ = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device_name, device_id});
  MS_EXCEPTION_IF_NULL(device_context_);
  MS_LOG(INFO) << "lzylog begin initialize device context_ device id : "
               << device_context_->device_context_key().device_id_;
  device_context_->Initialize();
  MS_LOG(INFO) << "lzylog end initialize device context_ device id : "
               << device_context_->device_context_key().device_id_;

  // Create and initialize EmbeddingCachePrefetchActor.
  embedding_cache_prefetch_actor_ = std::make_shared<EmbeddingCachePrefetchActor>(device_context_);
  MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);

  initialized_ = true;
}

bool EmbeddingCacheScheduler::ParseBatchIdsNum(const KernelGraphPtr &graph, size_t *batch_ids_num) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(batch_ids_num);

  const auto &kernels = graph->execution_order();
  for (const auto &kernel : kernels) {
    MS_EXCEPTION_IF_NULL(kernel);
    if (common::AnfAlgo::GetCNodeName(kernel) != kInitDatasetQueueOpName) {
      continue;
    }

    std::vector<std::vector<int64_t>> shapes;
    if (common::AnfAlgo::IsDynamicShape(kernel)) {
      shapes = common::AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel, "max_shapes");
    } else {
      shapes = common::AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel, "shapes");
    }
    auto types = common::AnfAlgo::GetNodeAttr<std::vector<TypePtr>>(kernel, "types");
    if (shapes.size() != types.size() || shapes.size() == 0 || types.size() == 0) {
      MS_LOG(ERROR) << "Invalid shapes of op[InitDataSetQueue]: shapes size " << shapes.size() << ", types size "
                    << types;
      return false;
    }

    const TypePtr &id_type = types.front();
    MS_EXCEPTION_IF_NULL(id_type);
    if (id_type->type_id() != kInt32->type_id() && id_type->type_id() != kInt->type_id()) {
      MS_LOG(ERROR) << "Emebdding cache mode need input ids with data type[" << kInt32->ToString() << " or "
                    << kInt->ToString() << "], but got[" << id_type->ToString() << "]";
      return false;
    }

    const auto &shape = shapes[0];
    *batch_ids_num = LongToSize(std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int64_t>()));
    return true;
  }
  return false;
}

void EmbeddingCacheScheduler::AllocMemForEmbeddingCacheTable(const KernelGraphPtr &graph) {
  if (allocated_embed_cache_mem_) {
    return;
  }

  embedding_cache_table_manager.Initialize();
  size_t batch_ids_num = 0;
  MS_EXCEPTION_IF_CHECK_FAIL(ParseBatchIdsNum(graph, &batch_ids_num), "Parse batch ids number failed.");
  embedding_cache_table_manager.set_batch_ids_num(batch_ids_num);
  embedding_cache_table_manager.AllocMemForEmbeddingCacheTable(device_context_);

  allocated_embed_cache_mem_ = true;
}

void EmbeddingCacheScheduler::SetCachedParameterAddress(const DeviceContext *device_context,
                                                        const KernelGraphPtr &graph) {
  if (!CheckEnableEmbeddingCache()) {
    return;
  }

  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(graph);
  AllocMemForEmbeddingCacheTable(graph);

  // Set cached parameter address by addr of embedding cache tables.
  const std::vector<AnfNodePtr> &input_nodes = graph->input_nodes();
  for (const auto &node : input_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    const std::string &param_name = node->fullname_with_scope();
    if (!embedding_cache_table_manager.IsEmbeddingCacheTable(param_name)) {
      continue;
    }

    // Create device address if not exist one.
    if (node->isa<Parameter>() && !NodeDeviceAddressExist(device_context, node, 0)) {
      auto output_size = common::AnfAlgo::GetOutputTensorNum(node);
      for (size_t index = 0; index < output_size; index++) {
        TypeId output_type_id = AnfAlgo::GetOutputDeviceDataType(node, index);
        if (output_type_id == kTypeUnknown) {
          output_type_id = common::AnfAlgo::GetOutputInferDataType(node, index);
        }

        size_t tensor_size = AnfAlgo::GetOutputTensorMemSize(node, index);
        auto device_address =
          device_context->CreateDeviceAddress(nullptr, tensor_size, AnfAlgo::GetOutputFormat(node, index),
                                              output_type_id, trans::GetRuntimePaddingShape(node, index));
        MS_EXCEPTION_IF_NULL(device_address);
        device_address->set_from_persistent_mem(true);
        MS_LOG(DEBUG) << "Create addr for node:" << common::AnfAlgo::GetNodeDebugString(node)
                      << " addr:" << device_address;
        AnfAlgo::SetOutputAddr(device_address, index, node.get());
      }

      const auto &device_address = AnfAlgo::GetMutableOutputAddr(node, 0);
      MS_EXCEPTION_IF_NULL(device_address);

      const auto &address = embedding_cache_table_manager.QueryHashTableAddr(param_name);
      MS_EXCEPTION_IF_NULL(address.addr);
      if (device_address->GetSize() != address.size) {
        MS_LOG(EXCEPTION) << "The device tensor size is inconformity of embedding cached parameter[" << param_name
                          << "], need size[" << device_address->GetSize() << "], but got size[" << address.size << "]";
      }
      device_address->set_ptr(address.addr);
    }
  }
}

void EmbeddingCacheScheduler::SetDataSetChannel(const std::string &actor_id,
                                                const std::vector<KernelGraphPtr> &graphs) {
  if (!CheckEnableEmbeddingCache()) {
    return;
  }

  for (const auto &graph : graphs) {
    MS_EXCEPTION_IF_NULL(graph);
    for (const auto &kernel_node : graph->execution_order()) {
      if (common::AnfAlgo::GetCNodeName(kernel_node) != kGetNextOpName) {
        continue;
      }

      if (!common::AnfAlgo::HasNodeAttr("shared_name", kernel_node)) {
        MS_LOG(EXCEPTION) << "Can not find attr[shared_name] of GetNext";
      }
      data_prepare_aid_to_data_channel_.emplace(actor_id,
                                                common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "shared_name"));
      break;
    }
  }

  for (const auto &item : data_prepare_aid_to_data_channel_) {  // lzylog
    MS_LOG(WARNING) << "lzylog actor set name: " << item.first << ", channel name: " << item.second;
  }  // lzylog
}

void EmbeddingCacheScheduler::Schedule() {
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

void EmbeddingCacheScheduler::IncreaseGraphStep(const std::string &actor_id) const {
  if (!CheckEnableEmbeddingCache()) {
    return;
  }

  auto iter = data_prepare_aid_to_data_channel_.find(actor_id);
  if (iter != data_prepare_aid_to_data_channel_.end()) {
    MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);
    MS_LOG(WARNING) << "lzylog begin IncreaseGraphStep";
    embedding_cache_prefetch_actor_->IncreaseGraphStep(iter->second);
  }
}

// void EmbeddingCacheScheduler::IncreaseGraphStep(const CNodePtr &data_node) const {
//   if (!CheckEnableEmbeddingCache()) {
//     return;
//   }

//   MS_EXCEPTION_IF_NULL(data_node);
//   if (common::AnfAlgo::GetCNodeName(data_node) != kGetNextOpName) {
//     MS_LOG(EXCEPTION)
//       << "Embedding cache mode need to be used in data sink mode, and the data kernel should be GetNext, but got["
//       << common::AnfAlgo::GetCNodeName(data_node) << "]";
//   }

//   if (!common::AnfAlgo::HasNodeAttr("shared_name", data_node)) {
//     MS_LOG(EXCEPTION) << "Can not find attr[shared_name] of GetNext";
//   }
//   std::string channel_name = common::AnfAlgo::GetNodeAttr<std::string>(data_node, "shared_name");

//   MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);
//   embedding_cache_prefetch_actor_->IncreaseGraphStep(channel_name);
// }

void EmbeddingCacheScheduler::Finalize() {
  if (!initialized_ || finalized_) {
    return;
  }

  MS_EXCEPTION_IF_NULL(embedding_cache_prefetch_actor_);
  // Stop the embedding cache prefetch_actor.
  embedding_cache_prefetch_actor_->Finalize();
  // Note:SyncEmbeddingTable

  embedding_cache_table_manager.Finalize();

  initialized_ = false;
  finalized_ = true;
}
}  // namespace runtime
}  // namespace mindspore
