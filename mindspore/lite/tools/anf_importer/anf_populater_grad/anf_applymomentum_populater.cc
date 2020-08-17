/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include <vector>
#include <memory>
#include "tools/anf_importer/anf_populater/anf_node_populater_registry.h"
#include "tools/anf_importer/anf_populater_grad/anf_applymomentum_populater.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"

namespace mindspore::lite {
int mindspore::lite::AnfApplyMomentumPopulater::Populate(const PrimitivePtr &prim, PrimitiveTValue *primitiveTValuePtr,
                                const std::vector<AnfNodePtr> &inputs) {
  auto attr = std::make_unique<schema::ApplyMomentumT>();
  auto primitive = std::make_unique<schema::PrimitiveT>();
  attr->useLocking = GetValue<bool>(prim->GetAttr("use_locking"));
  attr->useNesterov = GetValue<bool>(prim->GetAttr("use_nesterov"));
  attr->gradientScale = GetValue<float>(prim->GetAttr("gradient_scale"));

  primitive->value.type = schema::PrimitiveType_ApplyMomentum;
  primitive->value.value = attr.release();
  MS_ASSERT(primitiveTValuePtr != nullptr);
  primitiveTValuePtr->SetPrimitiveT(primitive.release());
  return 0;
}

AnfNodePopulaterRegistrar anfApplyMomentumParser("ApplyMomentum", new AnfApplyMomentumPopulater());
}  // namespace mindspore::lite
