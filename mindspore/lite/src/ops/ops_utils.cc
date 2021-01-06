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

#include <memory>
#include "src/ops/ops_utils.h"

#ifdef PRIMITIVE_WRITEABLE
#include "mindspore/core/ir/anf.h"

namespace mindspore {
namespace lite {
schema::PrimitiveT *GetPrimitiveT(const AnfNodePtr &node) {
  auto prim = GetValueNode<std::shared_ptr<Primitive>>(node);
  if (prim == nullptr) {
    MS_LOG(ERROR) << "primitive is nullptr";
    return nullptr;
  }

  if (prim->name() == "Softmax") {
    auto ms_primc = GetValueNode<std::shared_ptr<Softmax>>(node);
    return ms_primc != nullptr ? ops::MSOp2SchemaOp(ms_primc.get()) : nullptr;
  } else if (prim->name() == "AvgPoolFusion") {
    auto ms_primc = GetValueNode<std::shared_ptr<AvgPoolFusion>>(node);
    return ms_primc != nullptr ? ops::MSOp2SchemaOp(ms_primc.get()) : nullptr;
  } else if (prim->name() == "FullConnection") {
    auto ms_primc = GetValueNode<std::shared_ptr<FullConnection>>(node);
    return ms_primc != nullptr ? ops::MSOp2SchemaOp(ms_primc.get()) : nullptr;
  } else if (prim->name() == "Reshape") {
    auto ms_primc = GetValueNode<std::shared_ptr<Reshape>>(node);
    return ms_primc != nullptr ? ops::MSOp2SchemaOp(ms_primc.get()) : nullptr;
  } else {
    MS_LOG(ERROR) << "unsupported ms_prim type";
    return nullptr;
  }
}

}  // namespace lite
}  // namespace mindspore

#endif
