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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/gmm_v2_backward.h"

#include <string>
#include <utility>

#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"

namespace mindspore::prim {
namespace {
void CheckNumOfSequenceTensor(const AbstractBasePtr &abs, const std::string &op_name, const std::string &arg_name) {
  auto base_shape = abs->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  auto is_dyn_seq = base_shape->isa<abstract::DynamicSequenceShape>();
  if (is_dyn_seq) {
    MS_LOG(EXCEPTION) << "For " << op_name << "'s backward, the tensor num in '" << arg_name
                      << "' should not be dynamic, which is not supported.";
  }
  auto sequence_shape = base_shape->cast<abstract::TupleShapePtr>();
  MS_EXCEPTION_IF_NULL(sequence_shape);
  auto num = sequence_shape->size();
  if (num != kIndex1) {
    MS_EXCEPTION(ValueError) << "For " << op_name << "'s backward, the tensor num in '" << arg_name
                             << "' should be 1, but got " << num;
  }
}
}  // namespace

void CheckGmmV2BackwardInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const std::string &op_name = primitive->name();
  CheckNumOfSequenceTensor(input_args.at(kIndex0), op_name, "x");
  CheckNumOfSequenceTensor(input_args.at(kIndex1), op_name, "weight");
}

BeginFunction(GmmV2Backward, grad, x, weight, group_list, group_list_type) {
  auto ForEachTranspose = [&](const NodePtr &tensors, int64_t num) -> NodePtr {
    std::vector<NodePtr> results;
    for (int64_t i = 0; i < num; i++) {
      auto tensor_i = GetItem(tensors, Value(i));
      auto tensor_i_t = Call(Prim(TransposeExt), tensor_i, Value(-1), Value(-2));
      results.emplace_back(std::move(tensor_i_t));
    }
    return MakeTuple(results);
  };

  auto ForEachReShape = [&](const NodePtr &tensors, const NodePtr &target_tensors, int64_t num) -> NodePtrList {
    std::vector<NodePtr> results;
    for (int64_t i = 0; i < num; i++) {
      auto tensor_i = GetItem(tensors, Value(i));
      auto target_tensor_i = GetItem(target_tensors, Value(i));
      auto res = Reshape(tensor_i, Shape(target_tensor_i));
      results.emplace_back(std::move(res));
    }
    return results;
  };

  auto GmmV2 = [&](const NodePtr &x, const NodePtr &weight, const NodePtr &group_list, const NodePtr &group_list_type,
                   int64_t group_type_value) -> NodePtr {
    auto split_item = Value(3);
    auto group_type = Value(group_type_value);
    auto act_type = Value(0);
    auto none = Value(kNone);
    return Call(Prim(GroupedMatmulV4), x, weight, none, none, none, none, none, none, group_list, none, none, none,
                split_item, group_type, group_list_type, act_type);
  };

  auto x_num = 1;
  auto w_num = 1;

  auto xt = ForEachTranspose(x, x_num);
  auto wt = ForEachTranspose(weight, w_num);

  auto dx = GmmV2(grad, wt, group_list, group_list_type, 0);
  auto dw = GmmV2(xt, grad, group_list, group_list_type, 2);
  auto tmp = ForEachReShape(dw, weight, w_num);

  for (int64_t i = x_num - 1; i >= 0; i--) {
    tmp.insert(tmp.begin(), GetItem(dx, Value(i)));
  }
  auto all_gradients = MakeTuple(tmp);
  Return(all_gradients);
}
EndFunction(GmmV2Backward)
}  // namespace mindspore::prim
