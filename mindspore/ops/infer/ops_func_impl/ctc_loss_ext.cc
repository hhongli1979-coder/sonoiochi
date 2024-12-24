/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/ctc_loss_ext.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "utils/ms_context.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/core/include/utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
int GetDimOfOneTensors(const InferInfoPtr &tensor1, const int dim) {
  ShapeVector tensor1_shape = tensor1->GetShape();
  if (!tensor1->IsDynamicRank() && tensor1_shape[dim] != abstract::Shape::kShapeDimAny) {
    return tensor1_shape[dim];
  }

  return abstract::Shape::kShapeDimAny;
}

int GetDimOfTwoTensors(const InferInfoPtr &tensor1, const InferInfoPtr &tensor2, const int dim1, const int dim2) {
  ShapeVector tensor1_shape = tensor1->GetShape();
  if (!tensor1->IsDynamicRank() && tensor1_shape[dim1] != abstract::Shape::kShapeDimAny) {
    return tensor1_shape[dim1];
  }

  ShapeVector tensor2_shape = tensor2->GetShape();
  if (!tensor2->IsDynamicRank() && tensor2_shape[dim2] != abstract::Shape::kShapeDimAny) {
    return tensor2_shape[dim2];
  }

  return abstract::Shape::kShapeDimAny;
}

int64_t GetIntArrayMaxValueAndSum(const ArrayValue<int64_t> &intArrayValue) {
  int64_t maxLength = 0;
  for (size_t i = 0; i < intArrayValue.size(); i++) {
    if (static_cast<int64_t>(intArrayValue[i]) > maxLength) {
      maxLength = static_cast<int64_t>(intArrayValue[i]);
    }
  }
  return maxLength;
}
}  // namespace

ShapeArray CTCLossExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  // MS_LOG(ERROR) << "start of infer process here+++++++++++++++++";
  const int64_t kMulti = 2;
  const int64_t kAlignSize = 8;

  int64_t T = GetDimOfOneTensors(input_infos[kIndex0], kInputIndex0);
  int64_t N = GetDimOfTwoTensors(input_infos[kIndex0], input_infos[kIndex1], kInputIndex1, kInputIndex0);
  int64_t S = GetDimOfOneTensors(input_infos[kIndex1], kInputIndex1);
  int64_t padded_S = abstract::Shape::kShapeDimAny;

  auto S_array = input_infos[kIndex3]->GetArrayValue<int64_t>();
  // MS_LOG(ERROR) << "S1+++++++++++++++++" << padded_S;
  if (!S_array.has_value()) {
    padded_S = abstract::Shape::kShapeDimAny;
    // MS_LOG(ERROR) << "S2+++++++++++++++++" << padded_S;
  } else {
    if (S_array.value().HasUnknownValue()) {
      padded_S = abstract::Shape::kShapeDimAny;
      // MS_LOG(ERROR) << "S3+++++++++++++++++" << padded_S;
    } else {
      padded_S = GetIntArrayMaxValueAndSum(S_array.value());
      // MS_LOG(ERROR) << "S4+++++++++++++++++" << padded_S;
    }
  }
  // MS_LOG(ERROR) << "S5+++++++++++++++++" << padded_S;
  padded_S = (S == abstract::Shape::kShapeDimAny) ? abstract::Shape::kShapeDimAny : kMulti * padded_S + 1;
  // MS_LOG(ERROR) << "S6+++++++++++++++++" << padded_S;
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (padded_S != abstract::Shape::kShapeDimAny &&
      context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice) {
    padded_S = (padded_S + kAlignSize - 1) / kAlignSize * kAlignSize;
  }
  ShapeVector neg_log_shape = {N};
  ShapeVector log_alpha_shape = {N, T, padded_S};
  // MS_LOG(ERROR) << "end of infer process here+++++++++++++++++";
  // MS_LOG(ERROR) << "T+++++++++++++++++" << T;
  // MS_LOG(ERROR) << "N+++++++++++++++++" << N;
  // MS_LOG(ERROR) << "S+++++++++++++++++" << padded_S;
  return {neg_log_shape, log_alpha_shape};
}

std::vector<TypeId> CTCLossExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_args) const {
  auto type = input_args[kIndex0]->GetType();

  return {type, type};
}

}  // namespace ops
}  // namespace mindspore
