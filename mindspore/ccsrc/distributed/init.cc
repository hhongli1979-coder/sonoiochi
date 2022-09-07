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

#include "distributed/init.h"
#include <vector>
#include <string>
#include "distributed/recovery/recovery_context.h"

namespace mindspore {
namespace distributed {
using distributed::recovery::RecoveryContext;

bool Initialize() {
  if (!common::GetEnv(kEnvRole).empty()) {
    if (!InitializeCluster()) {
      MS_LOG(ERROR) << "Failed to initialize cluster.";
      return false;
    }

#if ((defined WITH_BACKEND) && (!defined _WIN32) && !defined(__APPLE__))
    auto node = cluster::ClusterContext::instance()->node();
    MS_EXCEPTION_IF_NULL(node);

    // Set the callback for the cluster node.
    auto callback = std::make_shared<std::function<void(void)>>([]() {
      if (!collective::CollectiveManager::instance()->Finalize()) {
        MS_LOG(EXCEPTION) << "Failed to finalize the collective communication lib.";
      }
    });
    node->set_abnormal_callback(callback);
    if (collective::CollectiveManager::instance()->initialized()) {
      return true;
    }

    if (cluster::ClusterContext::instance()->initialized()) {
      auto node_role = cluster::ClusterContext::instance()->node_role();
      if (node_role == kEnvRoleOfScheduler) {
        return true;
      } else {
        // Global rank id and size should be manually set if cluster is initialized by MindSpore communication
        // framework.
        collective::CollectiveManager::instance()->set_global_rank_id(node->rank_id());
        auto global_rank_size = cluster::ClusterContext::instance()->node_num(node_role);
        collective::CollectiveManager::instance()->set_global_rank_size(global_rank_size);

        if (RecoveryContext::GetInstance()->enable_recovery()) {
          RecoveryContext::GetInstance()->set_global_rank_id(node->rank_id());
          RecoveryContext::GetInstance()->set_global_rank_size(global_rank_size);
        }

        if (RecoveryContext::GetInstance()->enable_recovery()) {
          RecoveryContext::GetInstance()->ObtainGlobalLatestCkptInfo();
        }
      }
    }
  }
#endif
  if (!InitializeCollective()) {
    MS_LOG(ERROR) << "Failed to initialize collective communication.";
    return false;
  }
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

bool InitializeCluster() { return cluster::ClusterContext::instance()->Initialize(); }

bool FinalizeCluster() { return cluster::ClusterContext::instance()->Finalize(); }

bool InitializeCollective() { return collective::CollectiveManager::instance()->Initialize(); }

bool FinalizeCollective() { return collective::CollectiveManager::instance()->Finalize(); }
}  // namespace distributed
}  // namespace mindspore
