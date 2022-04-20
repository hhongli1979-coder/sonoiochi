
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_PLATFORM_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_PLATFORM_H_
#include "common/util/platform_info.h"

namespace mindspore {
namespace opt {
#define MS_CHECK_CUBE_VECTOR_SPLIT()                                                                            \
  do {                                                                                                          \
    fe::PlatformInfo platform_info;                                                                             \
    fe::OptionalInfo opti_compilation_info;                                                                     \
    fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, opti_compilation_info); \
    if (platform_info.ai_core_spec.cube_vector_split == 1) {                                                    \
      MS_LOG(INFO) << "Fusion pass not support cube vector split.";                                             \
      return;                                                                                                   \
    }                                                                                                           \
  } while (0)

#define MS_CHECK_CUBE_VECTOR_NOT_SPLIT()                                                                        \
  do {                                                                                                          \
    fe::PlatformInfo platform_info;                                                                             \
    fe::OptionalInfo opti_compilation_info;                                                                     \
    fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, opti_compilation_info); \
    if (platform_info.ai_core_spec.cube_vector_split != 1) {                                                    \
      MS_LOG(INFO) << "Fusion pass just support cube vector split.";                                            \
      return nullptr;                                                                                           \
    }                                                                                                           \
  } while (0)

#define MS_CHECK_CORE_CNT_32()                                                                                  \
  do {                                                                                                          \
    fe::PlatformInfo platform_info;                                                                             \
    fe::OptionalInfo opti_compilation_info;                                                                     \
    fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, opti_compilation_info); \
    if (platform_info.soc_info.ai_core_cnt != 32) {                                                             \
      MS_LOG(INFO) << "Fusion pass not support (ai_core_cnt != 32).";                                           \
      return nullptr;                                                                                           \
    }                                                                                                           \
  } while (0)

#define MS_PLAMFORM_INIT(version)                                                   \
  do {                                                                              \
    fe::PlatformInfo platform_info;                                                 \
    fe::OptionalInfo opti_compilation_info;                                         \
    fe::PlatformInfoManager &inst = fe::PlatformInfoManager::Instance();            \
    if (inst.InitializePlatformInfo() != 0) {                                       \
      MS_LOG(ERROR) << "Initialize PlatformInfo failed.";                           \
      return;                                                                       \
    }                                                                               \
    if (inst.GetPlatformInfo(version, platform_info, opti_compilation_info) != 0) { \
      MS_LOG(ERROR) << "GetPlatformInfo failed.";                                   \
      return;                                                                       \
    }                                                                               \
    opti_compilation_info.soc_version = version;                                    \
    inst.SetOptionalCompilationInfo(opti_compilation_info);                         \
  } while (0)

}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_PLATFORM_H_