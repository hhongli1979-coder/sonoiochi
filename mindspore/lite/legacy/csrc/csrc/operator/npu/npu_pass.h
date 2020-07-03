/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifdef SUPPORT_NPU
#ifndef MINDSPORE_PREDICT_NPU_PASS_H
#define MINDSPORE_PREDICT_NPU_PASS_H

#include "csrc/pass.h"
#include "operator/npu/npu_activation_pass.h"
#include "operator/npu/npu_subgraph_pass.h"
#include "operator/npu/npu_quant_pass.h"

#ifdef USE_HIAI_DDK
#include "HiAiModelManagerService.h"
#endif

namespace mindspore {
namespace predict_c {
#ifdef USE_HIAI_DDK
int AddNPUPass(PassManager &npuPassManager) {
  npuPassManager.AddPass(new (std::nothrow) NPUQuantPass());
  npuPassManager.AddPass(new (std::nothrow) NPUActivationPass());
  npuPassManager.AddPass(new (std::nothrow) NPUSubgraphPass());
  return RET_OK;
}
#else
int AddNPUPass(PassManager &npuPassManager) { return RET_OK; }
#endif
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_FORMAT_TRANS_PASS_H
#endif
