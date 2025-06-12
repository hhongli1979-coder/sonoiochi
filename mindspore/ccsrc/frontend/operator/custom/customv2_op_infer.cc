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
#include "frontend/operator/custom/customv2_op_infer.h"
#include "include/common/utils/utils.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindspore/ops/infer/custom.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "ms_extension/common/tensor.h"
#include "frontend/operator/custom/auto_infer_utils.h"
#include "frontend/operator/custom/utils.h"
#include "ms_extension/common/utils.h"

namespace mindspore {
namespace ops {
namespace {
std::string GetCustomOpName(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  if (!primitive->HasAttr(kCustomOpName)) {
    MS_LOG(EXCEPTION) << "Can not find custom attr [" << kCustomOpName << "].";
  }
  auto value = primitive->GetAttr(kCustomOpName);
  auto op_name = GetValue<std::string>(value);
  return op_name;
}

size_t GetCustomOutputNum(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  if (!primitive->HasAttr(kCustomOutputNum)) {
    MS_LOG(EXCEPTION) << "Can find find custom attr [" << kCustomOutputNum << "] for " << GetCustomOpName(primitive);
  }
  auto value = primitive->GetAttr(kCustomOutputNum);
  auto output_num = GetValue<size_t>(value);
  return output_num;
}

void CheckCustomOutput(const PrimitivePtr &primitive, size_t output_num, std::vector<ms::Tensor> output_tensors) {
  if (output_num != output_tensors.size()) {
    MS_LOG(EXCEPTION) << "For custom op [" << GetCustomOpName(primitive) << "], output num " << output_num
                      << " is not equal to output ms::Tensor num " << output_tensors.size();
  }
  if (output_num < 1) {
    MS_LOG(EXCEPTION) << "For custom op [" << GetCustomOpName(primitive) << "], output num " << output_num
                      << " is less than 1.";
  }
}
}  // namespace

BaseShapePtr CustomV2Infer::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto out_ms_tensors = AutoInferFunc(primitive, input_args);
  auto output_num = GetCustomOutputNum(primitive);
  CheckCustomOutput(primitive, output_num, out_ms_tensors);
  if (output_num == 1) {
    auto out_shape = out_ms_tensors[0].shape();
    return std::make_shared<abstract::Shape>(out_shape);
  } else {
    std::vector<abstract::BaseShapePtr> shapes;
    for (const auto &item : out_ms_tensors) {
      (void)shapes.emplace_back(std::make_shared<abstract::Shape>(item.shape()));
    }
    return std::make_shared<abstract::TupleShape>(shapes);
  }
}

TypePtr CustomV2Infer::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto out_ms_tensors = AutoInferFunc(primitive, input_args);
  auto output_num = GetCustomOutputNum(primitive);
  CheckCustomOutput(primitive, output_num, out_ms_tensors);
  if (output_num == 1) {
    auto out_type = out_ms_tensors[0].data_type();
    return TypeIdToType(out_type);
  } else {
    std::vector<TypePtr> types;
    for (const auto &item : out_ms_tensors) {
      (void)types.emplace_back(TypeIdToType(item.data_type()));
    }
    return std::make_shared<Tuple>(types);
  }
}

AbstractBasePtr CustomV2Infer::InferShapeAndType(const abstract::AnalysisEnginePtr & /* engine */,
                                                 const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  auto out_ms_tensors = AutoInferFunc(primitive, input_args);
  auto output_num = GetCustomOutputNum(primitive);
  CheckCustomOutput(primitive, output_num, out_ms_tensors);
  if (output_num == 1) {
    auto out_type = TypeIdToType(out_ms_tensors[0].data_type());
    auto out_shape = std::make_shared<abstract::Shape>(out_ms_tensors[0].shape());
    return MakeAbstract(out_shape, out_type);
  } else {
    std::vector<TypePtr> types;
    std::vector<abstract::BaseShapePtr> shapes;
    for (const auto &item : out_ms_tensors) {
      (void)types.emplace_back(TypeIdToType(item.data_type()));
      (void)shapes.emplace_back(std::make_shared<abstract::Shape>(item.shape()));
    }
    auto out_shape = std::make_shared<abstract::TupleShape>(shapes);
    auto out_type = std::make_shared<Tuple>(types);
    return MakeAbstract(out_shape, out_type);
  }
}

std::vector<ms::Tensor> CustomV2Infer::AutoInferFunc(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  auto infer_utils = std::make_shared<AutoInferUtils>();
  return infer_utils->AutoInfer(primitive, input_args);
}

REGISTER_PRIMITIVE_OP_CPP_INFER_IMPL(CustomV2, prim::kPrimCustomV2, CustomV2Infer, false);

}  // namespace ops
}  // namespace mindspore