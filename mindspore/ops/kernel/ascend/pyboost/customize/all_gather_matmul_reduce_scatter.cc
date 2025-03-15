/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <memory>
#include <string>
#include <unordered_map>
#include "kernel/ascend/pyboost/customize/all_gather_matmul_reduce_scatter.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"
#include "plugin/device/ascend/acl_ir/op_api_util.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr AllGatherMatmulReduceScatterAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                                  const BaseTensorPtr &input, const BaseTensorPtr &x2) {
  MS_LOG(EXCEPTION) << op->primitive()->name() << " AllGatherMatmulReduceScatter do not support PyNative.";
  return nullptr;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
