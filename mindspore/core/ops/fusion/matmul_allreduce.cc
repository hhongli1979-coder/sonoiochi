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

#include "ops/fusion/matmul_allreduce.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"

#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/base/type_id.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/math_ops.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "utils/ms_context.h"
#include "ops/lite_ops.h"
#include "ops/op_utils.h"
#include "ops/op_name.h"

namespace mindspore {
namespace ops {

void MatMulAllReduce::set_attr_transpose_a(bool transpose_a) {
  (void)AddAttr(kTransposeA, api::MakeValue(transpose_a));
}

void MatMulAllReduce::set_attr_transpose_b(bool transpose_b) {
  (void)AddAttr(kTransposeB, api::MakeValue(transpose_b));
}

bool MatMulAllReduce::get_attr_transpose_a() const {
  auto value_ptr = GetAttr(kTransposeA);
  return GetValue<bool>(value_ptr);
}

bool MatMulAllReduce::get_attr_transpose_b() const {
  auto value_ptr = GetAttr(kTransposeB);
  return GetValue<bool>(value_ptr);
}

void MatMulAllReduce::set_attr_group(const std::string& group) {
  (void)AddAttr(kHcclGroup, api::MakeValue(group));
}

std::string MatMulAllReduce::get_attr_group() const {
  auto value_ptr = GetAttr(kHcclGroup);
  return GetValue<std::string>(value_ptr);
}

void MatMulAllReduce::set_attr_reduce_op(const std::string& op) {
  auto value_ptr = GetAttr(kReduceOp);
  (void)AddAttr(kReduceOp, api::MakeValue(op));
}

std::string MatMulAllReduce::get_attr_reduce_op() const {
  auto value_ptr = GetAttr(kReduceOp);
  return GetValue<std::string>(value_ptr);
}

void MatMulAllReduce::set_attr_comm_reuse(int comm_reuse) {
  auto value_ptr = GetAttr("comm_reuse");
  (void)AddAttr(kCommReuse, api::MakeValue(comm_reuse));
}

int MatMulAllReduce::get_attr_comm_reuse() const {
  auto value_ptr = GetAttr(kCommReuse);
  return GetValue<int>(value_ptr);
}

MIND_API_OPERATOR_IMPL(MatMulAllReduce, BaseOperator);
class MatMulAllReduceInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();
    const int64_t input_num = 2;
    MS_LOG(DEBUG) << "MatMulAllReduce input_num:" << input_args.size();
    (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num,
                                             prim_name);

    const std::string op_name = primitive->name();
    auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);

    MS_EXCEPTION_IF_NULL(x);
    MS_EXCEPTION_IF_NULL(x->shape());
    auto y = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 1);
    MS_EXCEPTION_IF_NULL(y);
    MS_EXCEPTION_IF_NULL(y->shape());
    auto x_shp = x->shape()->shape();
    auto y_shp = y->shape()->shape();

    ValuePtr transpose_a_ptr = primitive->GetAttr("transpose_a");
    ValuePtr transpose_b_ptr = primitive->GetAttr("transpose_b");
    bool transpose_a = GetValue<bool>(transpose_a_ptr);
    bool transpose_b = GetValue<bool>(transpose_b_ptr);

    if (IsDynamicRank(x_shp) || IsDynamicRank(y_shp)) {
      ShapeVector ret_shape{abstract::Shape::kShapeRankAny};
      return std::make_shared<abstract::Shape>(ret_shape);
    }

    if (x_shp.size() == 1 && y_shp.size() == 1 && x_shp[0] == 0 && y_shp[0] == 0) {
      ShapeVector ret_shape;
      return std::make_shared<abstract::Shape>(ret_shape);
    }

    const size_t SHAPE_SIZE = 2;
    if (x_shp.size() != SHAPE_SIZE || y_shp.size() != SHAPE_SIZE) {
      MS_EXCEPTION(ValueError) << "MatMulAllReduce inputs should have the same dimension size and equal to 2.";
    }
    auto x_col = x_shp[(transpose_a ? 0 : 1)];
    auto y_row = y_shp[(transpose_b ? 1 : 0)];
    if (x_col != y_row && x_col >= 0 && y_row >= 0) {
      MS_EXCEPTION(ValueError) << "For 'MatMulAllReduce' the input dimensions must be equal, but got 'x1_col': "
                               << x_col << " and 'x2_row': " << y_row << ".";
    }

    ShapeVector ret_shape;
    auto make_shape = [&transpose_a, &transpose_b](ShapeVector &output, const ShapeVector xshp,
                                                   const ShapeVector yshp) -> void {
      if (!xshp.empty() && !yshp.empty()) {
        output.push_back(xshp[(transpose_a ? 1 : 0)]);
        output.push_back(yshp[(transpose_b ? 0 : 1)]);
      }
      return;
    };
    make_shape(ret_shape, x_shp, y_shp);
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(prim);
    auto prim_name = prim->name();
    const int64_t input_num = 1;
    (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num,
                                             prim_name);
    MS_EXCEPTION_IF_NULL(input_args[0]);
    auto x_type = input_args[0]->BuildType();
    MS_EXCEPTION_IF_NULL(x_type);
    if (!x_type->isa<TensorType>()) {
      MS_EXCEPTION(TypeError) << "For '" << prim_name << "', input must be a Tensor, but got: " << x_type->ToString()
                              << ".";
    }

    // The data type check is only migrated from the previous corresponding python code,
    // and need further confirmation is required
    const std::set<TypePtr> default_target_dtypes = {kInt8, kInt32, kFloat16, kFloat32};
    const std::set<TypePtr> target_dtypes = common_valid_types_with_bool;
    auto context_ptr = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context_ptr);
    auto is_ascend = (context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice);
    if (!is_ascend) {
      (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, target_dtypes, prim_name);
    } else {
      (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, default_target_dtypes, prim_name);
    }

    return x_type;
  }
};
REGISTER_PRIMITIVE_OP_INFER_IMPL(MatMulAllReduce, prim::kPrimMatMulAllReduce, MatMulAllReduceInfer, false);
}  // namespace ops
}  // namespace mindspore
