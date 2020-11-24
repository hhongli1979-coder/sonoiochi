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

#include "backend/optimizer/ascend/mindir/maxpool_with_argmax_unify_mindir.h"
#include <memory>
#include "backend/optimizer/common/helper.h"
#include "runtime/device/kernel_info.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "base/core_ops.h"
#include "utils/utils.h"

namespace mindspore {
namespace opt {

const BaseRef MaxPoolWithArgmaxUnifyMindIR::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VectorRef pattern({prim::kPrimMaxPoolWithArgmax, X});
  return pattern;
}

const AnfNodePtr MaxPoolWithArgmaxUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                       const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto maxpool_with_argmax = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(maxpool_with_argmax);

  TypeId argmax_dtype = kNumberTypeUInt16;
  if (AnfAlgo::IsDynamicShape(maxpool_with_argmax)) {
    return nullptr;
  }
  auto ksize = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(maxpool_with_argmax, kAttrKsize);
  auto output_shape = AnfAlgo::GetOutputInferShape(maxpool_with_argmax, 0);
  auto argmax_shape = output_shape;
  if (argmax_shape.size() != 4) {
    MS_LOG(DEBUG) << "argmax's infer shape size not equal 4";
  }

  argmax_shape[2] = ksize[1] * ksize[2];
  argmax_shape[3] = (output_shape[2]*output_shape[3] + 15) / 16 + 1;
  auto types = {AnfAlgo::GetOutputInferDataType(maxpool_with_argmax, 0), argmax_dtype};
  auto shapes = {output_shape, argmax_shape};
  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, maxpool_with_argmax.get());

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  return maxpool_with_argmax;
}
}
}