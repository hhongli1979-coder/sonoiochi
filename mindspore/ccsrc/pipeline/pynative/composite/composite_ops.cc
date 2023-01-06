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
#include "pipeline/pynative/composite/composite_irbuilder.h"
#include "include/common/utils/utils.h"
#include "ir/anf.h"

namespace mindspore::expander::composite {
REG_COMPOSITE_BUILDER("ReduceLogSumExp").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto input_x = ib->GetInput(kIndex0);
  auto axis = ib->GetInput(kIndex1);
  auto keep_dims = ib->GetAttr("keep_dims");
  const char *ret = getenv("EXPAND_NUM");
  auto expand_num = ret != nullptr ? std::string(ret) : std::string();
  auto x_max = ib->Emit(kReduceMaxOpName, {input_x, axis}, {{"keep_dims", keep_dims}});
  if (expand_num == "1") {
    return {x_max};
  }
  auto sub = ib->Sub(input_x, x_max);
  if (expand_num == "2") {
    return {x_max, sub};
  }
  auto exp = ib->Exp(sub);
  if (expand_num == "3") {
    return {x_max, sub, exp};
  }
  auto sumexp = ib->Emit(kReduceSumOpName, {exp, axis}, {{"keep_dims", keep_dims}});
  if (expand_num == "4") {
    return {x_max, sub, exp, sumexp};
  }
  auto logsumexp = ib->Log(sumexp);
  if (expand_num == "5") {
    return {x_max, sub, exp, sumexp, logsumexp};
  }
  auto res = ib->Add(logsumexp, x_max);
  return {res};
});
}  // namespace mindspore::expander::composite
