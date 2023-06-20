/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/enhancer/backend_recompute.h"
#include <memory>
#include <vector>
#include <map>
#include "backend/common/recompute/recompute.h"
#include "include/common/utils/recompute_helper.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_compile.h"
#include "mindspore/core/utils/ms_context.h"

namespace mindspore {
namespace opt {
bool BackendRecompute::Run(const FuncGraphPtr &func_graph) {
  return true;
}
}  // namespace opt
}  // namespace mindspore
