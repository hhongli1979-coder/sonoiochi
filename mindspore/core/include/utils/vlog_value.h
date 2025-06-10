/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_UTILS_VLOG_VALUE_H_
#define MINDSPORE_CORE_UTILS_VLOG_VALUE_H_
#ifndef ENABLE_ANDROID
#include "utils/log_adapter.h"

namespace mindspore {
constexpr int COMPONENT_START = 10000;  // vlog start level for component
constexpr int COMPONENT_RANGE = 100;    // number for levels allocated for each component
// clang-format off
#define NUM_ALIGN(val, base) (((val) + (base) - 1) / (base) * (base))
// clang-format on

// VLOG level definition and group
// NOTE: When adding new value to the enumeration, please add a record to map `used_tags` defined in method `void
// DispVerboseLogTags()` in file `mindspore/core/utils/log_adapter.cc`
enum VLogLevel : int {
  VL_INVALID = 0,  // invalid vlog level
  VL_FLOW = 1,     // start of end to end flow related log level

  VL_CORE = COMPONENT_START + (SM_CORE - 1) * COMPONENT_RANGE,          // 0. core
  VL_ANALYZER = COMPONENT_START + (SM_ANALYZER - 1) * COMPONENT_RANGE,  // 1. static analyzer
  VL_COMMON = COMPONENT_START + (SM_COMMON - 1) * COMPONENT_RANGE,      // 2. common

  VL_DEBUG = COMPONENT_START + (SM_DEBUG - 1) * COMPONENT_RANGE,  // 3. debug
  VL_PRINT_DUMP_V0 = VL_DEBUG,                                    // verbose level0 for print and tensordump, etc.
  VL_PRINT_DUMP_V1,                                               // verbose level1 for print and tensordump, etc.
  VL_DUMP,                                                        // tag is 10302, for O0/O1 device statistic dump.

  VL_OFFLINE_DEBUG = COMPONENT_START + (SM_OFFLINE_DEBUG - 1) * COMPONENT_RANGE,  // 4. offline debug
  VL_DEVICE = COMPONENT_START + (SM_DEVICE - 1) * COMPONENT_RANGE,                // 5. device
  VL_GE_ADPT = COMPONENT_START + (SM_GE_ADPT - 1) * COMPONENT_RANGE,              // 6. ge adapter
  VL_UCE = VL_GE_ADPT,                                                            // verbose log for uce function
  VL_UCE_DEVICE_MEM,                                        // verbose log for uce of type device memory error
  VL_UCE_HBM_MUTLI_BIT_ECC,                                 // verbose log for uce of type hbm mutit bit ecc error
  VL_GE_EXECUTOR,                                           // ge graph executor
  VL_IR = COMPONENT_START + (SM_IR - 1) * COMPONENT_RANGE,  // 7. IR
  VL_KERNEL = COMPONENT_START + (SM_KERNEL - 1) * COMPONENT_RANGE,                        // 8. kernel
  VL_MD = COMPONENT_START + (SM_MD - 1) * COMPONENT_RANGE,                                // 9. MindData
  VL_ME = COMPONENT_START + (SM_ME - 1) * COMPONENT_RANGE,                                // 10. MindExpression
  VL_EXPRESS = COMPONENT_START + (SM_EXPRESS - 1) * COMPONENT_RANGE,                      // 11. EXPRESS_IR
  VL_OPTIMIZER = COMPONENT_START + (SM_OPTIMIZER - 1) * COMPONENT_RANGE,                  // 12. optimzer
  VL_PARALLEL = COMPONENT_START + (SM_PARALLEL - 1) * COMPONENT_RANGE,                    // 13. parallel
  VL_PARSER = COMPONENT_START + (SM_PARSER - 1) * COMPONENT_RANGE,                        // 14. parser
  VL_PIPELINE = COMPONENT_START + (SM_PIPELINE - 1) * COMPONENT_RANGE,                    // 15. ME pipeline
  VL_PRE_ACT = COMPONENT_START + (SM_PRE_ACT - 1) * COMPONENT_RANGE,                      // 16. pre-activate
  VL_PYNATIVE = COMPONENT_START + (SM_PYNATIVE - 1) * COMPONENT_RANGE,                    // 17. PyNative
  VL_SESSION = COMPONENT_START + (SM_SESSION - 1) * COMPONENT_RANGE,                      // 18. session
  VL_UTILS = COMPONENT_START + (SM_UTILS - 1) * COMPONENT_RANGE,                          // 19. utils
  VL_VM = COMPONENT_START + (SM_VM - 1) * COMPONENT_RANGE,                                // 20. VM
  VL_PROFILER = COMPONENT_START + (SM_PROFILER - 1) * COMPONENT_RANGE,                    // 21. profiler
  VL_PS = COMPONENT_START + (SM_PS - 1) * COMPONENT_RANGE,                                // 22. Parameter Server
  VL_PI = COMPONENT_START + (SM_PI - 1) * COMPONENT_RANGE,                                // 23. PIJIT
  VL_FL = COMPONENT_START + (SM_FL - 1) * COMPONENT_RANGE,                                // 24. Federated Learning
  VL_DISTRIBUTED = COMPONENT_START + (SM_DISTRIBUTED - 1) * COMPONENT_RANGE,              // 25. Distributed
  VL_DISTRIBUTED_FD,                                                                      //    Distributed socket fd
  VL_DISTRIBUTED_TRACE,                                                                   //    Distributed trace
  VL_LITE = COMPONENT_START + (SM_LITE - 1) * COMPONENT_RANGE,                            // 26. LITE
  VL_ARMOUR = COMPONENT_START + (SM_ARMOUR - 1) * COMPONENT_RANGE,                        // 27. ARMOUR
  VL_HCCL_ADPT = COMPONENT_START + (SM_HCCL_ADPT - 1) * COMPONENT_RANGE,                  // 28. Hccl Adapter
  VL_RUNTIME_FRAMEWORK = COMPONENT_START + (SM_RUNTIME_FRAMEWORK - 1) * COMPONENT_RANGE,  // 29. Runtime framework
  VL_RUNTIME_FRAMEWORK_ACTOR,
  VL_RUNTIME_FRAMEWORK_KERNEL,
  VL_RUNTIME_FRAMEWORK_DEVICE_ADDRESS,
  VL_RUNTIME_FRAMEWORK_ACTOR_MSG,
  VL_RUNTIME_FRAMEWORK_MEMORY,
  VL_RUNTIME_FRAMEWORK_PRINT_PROF,
  VL_RUNTIME_FRAMEWORK_OTHER,
  VL_RUNTIME_FRAMEWORK_MEMORY_ALLOCATE_CHECK = VL_RUNTIME_FRAMEWORK + COMPONENT_RANGE - 1,
  VL_GE = COMPONENT_START + (SM_GE - 1) * COMPONENT_RANGE,  // 30. GraphEngine
  VL_ASCEND_KERNEL_SELECT = VL_GE,                          // print ascend kernel select
  VL_ASCEND_SILENT_CHECK,                                   // silent check

  VL_API = COMPONENT_START + (SM_API - 1) * COMPONENT_RANGE,                        // 31. MindAPI
  VL_SYMBOLIC_SHAPE = COMPONENT_START + (SM_SYMBOLIC_SHAPE - 1) * COMPONENT_RANGE,  // 32. symbolic shape
  VL_GRAPH_KERNEL = COMPONENT_START + (SM_GRAPH_KERNEL - 1) * COMPONENT_RANGE,      // 33. graph kernel fusion
  VL_LLM_BOOST = COMPONENT_START + (SM_LLM_BOOST - 1) * COMPONENT_RANGE,            // 34. llm boost

  VL_USER_CUSTOM = NUM_ALIGN(COMPONENT_START + (NUM_SUBMODUES - 1) * COMPONENT_RANGE,
                             COMPONENT_START),  // start of user defined vlog level
  VL_DISP_VLOG_TAGS = VL_USER_CUSTOM,           // print already used vlog tags
  VL_CUSTOM_OP                                  // index 20001
};
}  // namespace mindspore
#endif
#endif  // MINDSPORE_CORE_UTILS_VLOG_VALUE_H_
