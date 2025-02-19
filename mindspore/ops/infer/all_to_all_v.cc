/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "infer/all_to_all_v.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ir/dtype/tensor_type.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "utils/anf_utils.h"

namespace mindspore {
namespace ops {
namespace {
static constexpr size_t kInputNum1 = 1;
static constexpr size_t kInputNum3 = 3;
}  // namespace
MIND_API_OPERATOR_IMPL(AlltoAllV, BaseOperator);
class AlltoAllVInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    const auto prim_name = primitive->name();
    MS_EXCEPTION_IF_NULL(input_args[0]);
    if (!(input_args[0]->isa<abstract::AbstractTensor>())) {
      MS_LOG(INFO) << "AlltoAllV input must be tensor.";
    }
    BaseShapePtr shape;
    std::vector<int64_t> recv_numel_list;
    if (input_args.size() == kInputNum1) {
      (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kInputNum1,
                                               prim_name);
      recv_numel_list = GetValue<std::vector<int64_t>>(primitive->GetAttr("recv_numel_list"));
    } else if (input_args.size() == kInputNum3) {
      (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kInputNum3,
                                               prim_name);
      // recv_numel_list = GetValue<std::vector<int64_t>>(input_args[kIndex2]);

      auto value = GetArrayValue<int64_t>(input_args[kIndex2]);
      if (!value.has_value() || value.value().HasUnknownValue()) {
        // MS_LOG(ERROR) << "AlltoAllV input2 must be list.";
        return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::Shape::kShapeDimAny});
      }
      recv_numel_list = value.value().ToVector();

    } else {
      MS_LOG(EXCEPTION) << "AlltoAllV input numbers must be 1 or 3.";
    }
    int64_t output_numel = 0;
    MS_LOG(INFO) << "AlltoAllVInfer: ==========>>recv_numel_list: " << recv_numel_list; 
    for (size_t i = 0; i < recv_numel_list.size(); i++) {
      if (recv_numel_list[i] < 0) {
        output_numel = abstract::Shape::kShapeDimAny;
        // MS_LOG(ERROR) << "inside if ==========>>output_numel: " << output_numel; 
        break;
      }
      output_numel += recv_numel_list[i];
    // MS_LOG(ERROR) << "inside for ==========>>output_numel: " << output_numel; 
    }
    // MS_LOG(ERROR) << "AlltoAllVInfer: ==========>>output_numel: " << output_numel;
    // if (output_numel == 0) {
    //   return std::make_shared<abstract::TensorShape>(ShapeVector{});
    // }
    return std::make_shared<abstract::TensorShape>(ShapeVector{output_numel});
  }

  TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(prim);
    const auto prim_name = prim->name();
    auto context_ptr = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context_ptr);

    // flag to check different valid types on ascend
    auto is_ascend = (context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice);

    MS_EXCEPTION_IF_NULL(input_args[0]);
    if (!(input_args[0]->isa<abstract::AbstractTensor>())) {
      MS_LOG(INFO) << "AlltoAllV input must be tensor.";
    }

    auto x_type = input_args[0]->GetType();
    if (!is_ascend) {
      (void)CheckAndConvertUtils::CheckTypeValid("x", x_type, common_valid_types, prim_name);
    } else {
      (void)CheckAndConvertUtils::CheckTypeValid("x", x_type, common_valid_types_with_bool, prim_name);
    }
    return x_type->Clone();
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    const auto prim_name = primitive->name();
    if (input_args.size() == kInputNum3) {
      (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 3, prim_name);
    } else {
      (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 1, prim_name);
    }
    auto type = InferType(primitive, input_args);
    auto shape = InferShape(primitive, input_args);
    return abstract::MakeAbstract(shape, type);
  }
  std::set<int64_t> GetValueDependArgIndices() const override { return {1, 2}; }
};
REGISTER_PRIMITIVE_OP_INFER_IMPL(AlltoAllV, prim::kPrimAlltoAllV, AlltoAllVInfer, false);
};  // namespace ops
}  // namespace mindspore
