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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_FFTS_UTILS_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_FFTS_UTILS_H_
#include <string>
#include <vector>
#include <utility>
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/type_id.h"

namespace mindspore {
namespace opt {
AnfNodePtr CopyPrimNodeWithAttrs(const CNodePtr &node);

std::optional<std::string> GetDefaultLibDirPath();

std::optional<std::string> GetCustomLibDirPath();

std::string GetLibDirPath();

void SetFFTSExecOrder(const std::vector<CNodePtr> &node_list);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_FFTS_UTILS_H_
