/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/gmm_v2_backward_fusion.h"

#include <string>

#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/gmm_common_utils.h"

namespace mindspore::prim {
void CheckGmmV2BackwardFusionInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const std::string &op_name = primitive->name();
  CheckNumOfSequenceTensor(input_args.at(kIndex1), kIndex1, op_name, "weight");
}

BeginFunction(GmmV2BackwardFusion, grad, weight, group_list, group_list_type) {
  auto ForEachTranspose = [&](const NodePtr &tensors) {
    auto tensors_num = SequenceLen(tensors);
    auto idxes = Call(Prim(MakeRange), tensors_num);

    auto loop_func = [&](const NodePtr &ori_tensors, const NodePtr &idx) {
      auto tensor_i = GetItem(ori_tensors, idx);
      auto tensor_i_t = Call(Prim(TransposeExt), tensor_i, Value(-1), Value(-2));
      Return(Tuple(ori_tensors, tensor_i_t));
    };

    auto out = Scan(loop_func, tensors, idxes);

    return ListToTuple(GetItem(out, Value(1)));
  };

  auto GmmV2 = [&](const NodePtr &x, const NodePtr &weight, const NodePtr &group_list, const NodePtr &group_list_type,
                   int64_t group_type_value) -> NodePtr {
    auto split_item = Value(3);
    auto group_type = Value(group_type_value);
    auto act_type = Value(0);
    auto none = NewValueNode(kNone);
    return Call(Prim(GroupedMatmulV4), x, weight, none, none, none, none, none, none, group_list, none, none, none,
                split_item, group_type, group_list_type, act_type);
  };

  auto wt = ForEachTranspose(weight);
  auto dx = GmmV2(grad, wt, group_list, group_list_type, 0);

  Return(dx);
}
EndFunction(GmmV2BackwardFusion)
}  // namespace mindspore::prim
