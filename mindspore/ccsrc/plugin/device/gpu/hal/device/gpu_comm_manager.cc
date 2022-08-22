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

#include "include/common/utils/comm_manager.h"
#include "include/common/utils/convert_utils.h"
#include "utils/ms_context.h"
#include "include/common/utils/parallel_context.h"
#ifndef _MSC_VER
#include "plugin/device/gpu/hal/device/distribution/collective_init.h"
#endif

#ifndef _MSC_VER
using CollectiveInitializer = mindspore::device::gpu::CollectiveInitializer;
using CreateCommGroupFunc = mindspore::device::gpu::CreateCommGroupFunc;
using GetRankIDByGroupFunc = mindspore::device::gpu::GetRankIDByGroupFunc;
using GetGroupSizeFunc = mindspore::device::gpu::GetGroupSizeFunc;
using DestroyGroupFunc = mindspore::device::gpu::DestroyGroupFunc;
#endif

namespace mindspore {
namespace {

#ifndef _MSC_VER
constexpr char kNcclWorldGroup[] = "nccl_world_group";
#endif

class GpuCommManager : public CommManager {
 public:
  GpuCommManager() : CommManager("nccl") {}
  ~GpuCommManager() override = default;

  bool CreateGroupSync(const std::string &group, const std::vector<unsigned int> &rank_id_list) const override {
#ifndef _MSC_VER
    bool ret = CollectiveInitializer::instance().CreateCommunicationGroup(group, rank_id_list);
    if (!ret) {
      MS_LOG(ERROR) << "Failed to create group " << group << " for rank id list " << rank_id_list;
      return ret;
    }

    MS_LOG(INFO) << "Successfully create group " << group << " for rank id list " << rank_id_list;
    return ret;
#else
    MS_LOG(ERROR) << "CreateGroupSync not be supported on windows.";
    return false;
#endif
  }

  bool GetRankID(const std::string &group, unsigned int *rank_id) const override {
#ifndef _MSC_VER
    *rank_id = CollectiveInitializer::instance().GetRankIDByGroup(group);
    MS_LOG(DEBUG) << "This process rank id is " << *rank_id << " in group " << group;
    return true;
#else
    MS_LOG(ERROR) << "GetRankID not be supported on windows.";
    return false;
#endif
  }

  bool GetRankSize(const std::string &group, unsigned int *rank_size) const override {
#ifndef _MSC_VER
    *rank_size = CollectiveInitializer::instance().GetGroupSize(group);
    MS_LOG(DEBUG) << "Group " << group << " size is " << *rank_size;
    return true;
#else
    MS_LOG(ERROR) << "GetRankSize not be supported on windows.";
    return false;
#endif
  }

  bool DestroyGroup(const std::string &group) const override {
#ifndef _MSC_VER
    bool ret = CollectiveInitializer::instance().DestroyCommunicationGroup(group);
    if (!ret) {
      MS_LOG(ERROR) << "Failed to destroy group " << group;
      return ret;
    }

    MS_LOG(INFO) << "Successfully destroy group " << group;
    return ret;
#else
    MS_LOG(ERROR) << "DestroyGroup not be supported on windows.";
    return false;
#endif
  }

  uint32_t GetRank() override {
    uint32_t rank_id = 0;
    auto parallel_context = parallel::ParallelContext::GetInstance();
    MS_EXCEPTION_IF_NULL(parallel_context);
    if (parallel_context->parallel_mode() != parallel::kStandalone) {
#ifndef _MSC_VER
      // Check NCCL inited.
      if (!CollectiveInitializer::instance().collective_inited()) {
        MS_LOG(DEBUG) << "NCLL not inited, return rank_id = 0";
        return rank_id;
      }
      if (!GetRankID(kNcclWorldGroup, &rank_id)) {
        MS_LOG(EXCEPTION) << "Get rank id failed.";
      }
#else
      MS_LOG(INFO) << "NCLL not be supported on windows, return rank_id = 0";
      return rank_id;
#endif
    }
    return rank_id;
  }
};
COMM_MANAGER_REG(kGPUDevice, std::make_shared<GpuCommManager>());
}  // namespace
}  // namespace mindspore
