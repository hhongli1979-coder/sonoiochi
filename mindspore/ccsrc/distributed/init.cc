/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "include/backend/distributed/init.h"
#include <vector>
#include <string>
#include <memory>
#include "include/backend/distributed/recovery/recovery_context.h"
#include "include/backend/debug/tft_adapter/tft_wait_sem.h"
#include "runtime/graph_scheduler/graph_scheduler.h"
#include "runtime/graph_scheduler/embedding_cache_scheduler.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pipeline/pipeline.h"
#include "utils/profile.h"
#include "utils/log_adapter.h"


namespace mindspore {
namespace distributed {
using distributed::recovery::RecoveryContext;
using mindspore::debug::tft::TFTWaitSem;

bool Initialize() {
  MS_LOG(WARNING) << "****/distributed/init.cc Initialize start*****";
  double t1 = GetTime();
  // If this process participates in the cluster building, we need to initialize cluster context.
  PROF_START(distributed_cluster_init);
  if (common::UseDynamicCluster()) {
    if (!InitializeCluster()) {
      MS_LOG(EXCEPTION)
        << "Failed to initialize distributed job cluster because some processes in the cluster are not successfully "
           "spawned. You can run command: 'grep -rn -E 'ERROR|CRITICAL' -C 10' in your log directory to filter out "
           "error info. It may be one of the following reasons:\n1."
        << kWorkerProcessNotEnoughError << "\n2." << kSchedPortOccupiedError << "\n3."
        << kSchedWorkerAddrNotConsistentError;
    }
  }
  PROF_END(distributed_cluster_init);
  double t2 = GetTime();
  MS_LOG(WARNING) << "****/distributed/init.cc Initialize t2-t1 time: " << t2 - t1;

  PROF_START(distributed_collective_init);
  // Initialize the collective manager regardless of whether the cluster is initialized or not.
  if (!InitializeCollective()) {
    MS_LOG(EXCEPTION)
      << "Failed to initialize collective communication because some processes in the cluster are not successfully "
         "spawned. You can run command: 'grep -rn -E 'ERROR|CRITICAL' -C 10' in your log directory to filter out error "
         "info.";
  }
  PROF_END(distributed_collective_init);
  double t3 = GetTime();
  MS_LOG(WARNING) << "****/distributed/init.cc Initialize t3-t2 time: " << t3 - t2;

  // If this is a scheduler node, it does not need to execute other codes like graph compiling and running. We should
  // finalize it immediately.
  if (cluster::ClusterContext::instance()->initialized() &&
      cluster::ClusterContext::instance()->node_role() == kEnvRoleOfScheduler) {
    double t31 = GetTime();

    MS_LOG(INFO) << "Scheduler starts to wait for cluster to exit.";
    (void)cluster::ClusterContext::instance()->Finalize(UINT32_MAX);

    // Release PyNative resources.
    runtime::Pipeline::Get().WaitAll();
    runtime::OpExecutor::GetInstance().WorkerJoin();
    MS_LOG(INFO) << "Scheduler ends waiting for cluster to exit.";
    double t32 = GetTime();
    MS_LOG(WARNING) << "****/distributed/init.cc Initialize t32-t31 time: " << t32 - t31;
    exit(0);
    return true;
  }
  double t4 = GetTime();
  MS_LOG(WARNING) << "****/distributed/init.cc Initialize t4-t3 time: " << t4 - t3;


  MsException::Instance().CheckException();
  double t5 = GetTime();
  MS_LOG(WARNING) << "****/distributed/init.cc Initialize total time: " << t5 - t1 << "t5-t4: " << t5-t4;

  return true;
}

bool Finalize() {
  if (!FinalizeCollective()) {
    MS_LOG(ERROR) << "Failed to finalize collective communication.";
    return false;
  }

  if (!FinalizeCluster()) {
    MS_LOG(ERROR) << "Failed to finalize cluster.";
    return false;
  }

  return true;
}

bool InitializeCluster() {
  MS_LOG(WARNING) << "****InitializeCluster start*****";
  double t1 = GetTime();
  if (!cluster::ClusterContext::instance()->Initialize()) {
    MS_LOG(ERROR) << "Failed to initialize cluster.";
    return false;
  }
  double t2 = GetTime();
  MS_LOG(WARNING) << "****InitializeCluster  t2-t1 time: " << t2 - t1;

#if ((defined ENABLE_CPU) && (!defined _WIN32) && !defined(__APPLE__))
  double t3 = GetTime();
  auto node = cluster::ClusterContext::instance()->node();
  MS_EXCEPTION_IF_NULL(node);
  double t4 = GetTime();

  // Set the callback for the cluster node.
  auto callback = std::make_shared<std::function<void(void)>>([]() {
    MS_LOG(INFO) << "Callback on exception is called.";
    if (TFTWaitSem::IsEnable()) {
      MS_LOG(DEBUG) << "Start waiting for TFT.";
      TFTWaitSem::GetInstance().Wait();
      MS_LOG(DEBUG) << "End waiting for TFT.";
    }

    MS_LOG(DEBUG) << "Start finalizing CollectiveManager in abnormal callback.";
    if (!collective::CollectiveManager::instance()->Finalize()) {
      MS_LOG(EXCEPTION) << "Failed to finalize the collective communication lib.";
    }
    MS_LOG(DEBUG) << "End finalizing CollectiveManager in abnormal callback.";

    MS_LOG(DEBUG) << "Start aborting rpc_node_scheduler.";
    // Abort graph scheduler to avoid hang in rpc communication.
    auto &graph_scheduler = runtime::GraphScheduler::GetInstance();
    if (graph_scheduler.initialized() && graph_scheduler.rpc_node_scheduler() != nullptr) {
      graph_scheduler.rpc_node_scheduler()->Abort();
    }
    MS_LOG(DEBUG) << "End aborting rpc_node_scheduler.";

    MS_LOG(INFO) << "Begin finalize the EmbeddingCacheScheduler.";
    runtime::EmbeddingCacheScheduler::GetInstance().Finalize(false);
    MS_LOG(INFO) << "End finalize the EmbeddingCacheScheduler.";
    // Forcibly Kill this process.
    (void)kill(getpid(), SIGTERM);
  });
  double t5 = GetTime();
  node->set_abnormal_callback(callback);
  double t6 = GetTime();
  if (cluster::ClusterContext::instance()->initialized() && !collective::CollectiveManager::instance()->initialized()) {
    // Scheduler don't use collective communication library.
    const auto &cluster_ctx = cluster::ClusterContext::instance();
    MS_EXCEPTION_IF_NULL(cluster_ctx);
    if (cluster_ctx->node_role() != kEnvRoleOfScheduler) {
      // Global rank id and size should be manually set if cluster is initialized by MindSpore communication framework.
      collective::CollectiveManager::instance()->set_global_rank_id(node->rank_id());
      auto global_rank_size = cluster_ctx->node_num(cluster_ctx->node_role());
      collective::CollectiveManager::instance()->set_global_rank_size(global_rank_size);

      if (RecoveryContext::GetInstance()->enable_recovery()) {
        RecoveryContext::GetInstance()->set_global_rank_id(node->rank_id());
        RecoveryContext::GetInstance()->set_global_rank_size(global_rank_size);
      }
    }
  }
  double t7 = GetTime();
  MS_LOG(WARNING) << "****InitializeCluster  t7-t3 time: " << t7 - t3 << "t4-t3: " << t4-t3 << " t5-t4: " << t5-t4 <<  "t6-t5: " << t6-t5 << "t7-t6: " << t7-t6;
#endif
  return true;
}

bool FinalizeCluster() { return cluster::ClusterContext::instance()->Finalize(); }

bool InitializeCollective() {
  MS_LOG(WARNING) << "****InitializeCollective start*****";
  double t1 = GetTime();
  if (collective::CollectiveManager::instance()->initialized()) {
    return true;
  }
  double t2 = GetTime();
  MS_LOG(WARNING) << "****InitializeCollective  t2-t1 time: " << t2 - t1;

  if (cluster::ClusterContext::instance()->initialized() &&
      cluster::ClusterContext::instance()->node_role() == kEnvRoleOfScheduler) {
    MS_LOG(INFO) << "Scheduler node does not need to initialize collective communication.";
    return true;
  }
  double t3 = GetTime();
  MS_LOG(WARNING) << "****InitializeCollective  t3-t2 time: " << t3 - t2;

  if (!collective::CollectiveManager::instance()->Initialize()) {
    return false;
  }
  double t4 = GetTime();

  MS_LOG(WARNING) << "****InitializeCollective  t4-t3 time: " << t4 - t3;

  if (RecoveryContext::GetInstance()->enable_recovery()) {
    RecoveryContext::GetInstance()->ObtainGlobalLatestCkptInfo();
  }
  double t5 = GetTime();
  MS_LOG(WARNING) << "****InitializeCollective  t5-t4 time: " << t5 - t4;

  return true;
}

bool FinalizeCollective() { return collective::CollectiveManager::instance()->Finalize(); }

void set_cluster_exit_with_exception() { cluster::ClusterContext::instance()->set_cluster_exit_with_exception(); }

bool cluster_exit_with_exception() { return cluster::ClusterContext::instance()->cluster_exit_with_exception(); }
}  // namespace distributed
}  // namespace mindspore
