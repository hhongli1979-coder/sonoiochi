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

#include "ps/server/kernel/async_fed_avg_kernel.h"

namespace mindspore {
namespace ps {
REG_AGGR_KERNEL_TWO(AsyncFedAvg,
                    ParamNameAndType()
                      .AddInputNameAndType("weight", kNumberTypeFloat32)
                      .AddInputNameAndType("data_size", kNumberTypeUInt64)
                      .AddInputNameAndType("new_weight", kNumberTypeFloat32)
                      .AddInputNameAndType("new_data_size", kNumberTypeUInt64)
                      .AddInputNameAndType("server_iteration", kNumberTypeUInt64)
                      .AddInputNameAndType("client_iteration", kNumberTypeUInt64),
                    AsyncFedAvgKernel, float, size_t)
}  // namespace ps
}  // namespace mindspore
