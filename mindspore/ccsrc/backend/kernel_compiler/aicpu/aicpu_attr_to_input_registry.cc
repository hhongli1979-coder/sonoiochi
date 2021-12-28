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

#include "aicpu_attr_to_input_registry.h"

#include "base/core_ops.h"
#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {
std::map<string, std::vector<std::pair<string, size_t>>> AicpuAttrToInputMap = {
   {prim::kPrimConcat->name(), {{"axis", 0}}}
};

bool GetAicpuOpAttrToInputInfo(const CNodePtr &kernel_node, std::vector<std::pair<string, size_t>> *info) {
  std::string op_name = AnfAlgo::GetCNodeName(kernel_node);
  if (AicpuAttrToInputMap.find(op_name) == AicpuAttrToInputMap.end()) {
    return false;
  } else {
    *info = AicpuAttrToInputMap[op_name];
    return true;
  }
}
}  // namespace kernel
}  // namespace mindspore
