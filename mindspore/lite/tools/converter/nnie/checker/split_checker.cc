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

#include "tools/converter/nnie/checker/split_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool SplitChecker::Check(CNodePtr op) {
  auto abstract = op->abstract();
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "node " << op->fullname_with_scope() << " abstract is nullptr";
    return RET_ERROR;
  }
  if (utils::isa<abstract::AbstractTuple>(abstract)) {
    auto abstract_tuple = abstract->cast<abstract::AbstractTuplePtr>();
    auto elements = abstract_tuple->elements();
    if (elements.size() > 32) {
      return false;
    }
  }
  return true;
}

OpCheckerRegistrar g_SplitChecker("Split", new SplitChecker());
}  // namespace lite
}  // namespace mindspore