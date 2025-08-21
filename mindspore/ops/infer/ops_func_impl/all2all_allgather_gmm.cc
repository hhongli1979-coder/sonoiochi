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

#include "infer/ops_func_impl/all2all_allgather_gmm.h"

#include <algorithm>
#include <string>
#include <numeric>
#include <vector>
#include <set>

#include "ops_utils/op_constants.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "ir/dtype.h"

namespace mindspore {
namespace ops {
ShapeArray All2allAllgatherGmmFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                   const InferInfoPtrList &input_infos) const {
  auto x_shp = input_infos[kIndex0]->GetShape();
  auto y_shp = input_infos[kIndex1]->GetShape();
  auto outputsize = input_infos[-1]->GetShape();
  if (x_shp.size() != kDim2) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the input 'matA' must be a 2D dimensional Tensor, but got " << x_shp.size()
                             << "D shape " << x_shp;
  }
  if (y_shp.size() != kDim3) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the input 'matB' must be a 3D dimensional Tensor, but got " << y_shp.size()
                             << "D shape " << y_shp;
  }
  int64_t x_col = x_shp[kIndex1];
  int64_t y_row = y_shp[kIndex1];
  if (x_col != y_row) {
    MS_EXCEPTION(ValueError)
      << "For " << primitive->name()
      << ", the elements of the input 'matA' should be same as the elements of the input 'matB', with input shape "
      << x_shp << ", other shape " << y_shp;
  }

  ShapeVector ret_shape;
  auto make_shape = [](ShapeVector &output, const ShapeVector xshp, const ShapeVector yshp) -> void {
    if (!xshp.empty() && !yshp.empty()) {
      output.push_back(xshp[kIndex0]);
      output.push_back(yshp[kIndex0]);
    }
    return;
  };
  make_shape(ret_shape, x_shp, outputsize);
  MS_LOG(WARNING) << "ret_shape is :" << ret_shape;
  return {ret_shape};
}

std::vector<TypeId> All2allAllgatherGmmFuncImpl::InferType(const PrimitivePtr &primitive,
                                                           const InferInfoPtrList &input_infos) const {
  const std::set<TypeId> valid_types1{kNumberTypeBFloat16, kNumberTypeFloat16, kNumberTypeInt8};
  const std::set<TypeId> valid_types2{kNumberTypeInt32};
  const std::set<TypeId> valid_types3{kNumberTypeInt64, kNumberTypeFloat32};
  const std::set<TypeId> valid_types4{kNumberTypeBFloat16, kNumberTypeFloat16};
  const std::set<TypeId> valid_types5{kNumberTypeFloat32};

  const auto &prim_name = primitive->name();
  const auto &x_type = input_infos[kIndex0]->GetType();
  const auto &weight_type = input_infos[kIndex1]->GetType();
  const auto &global_tokens_per_expert_matrix_type = input_infos[kIndex2]->GetType();
  const auto &max_output_size_type = input_infos[kIndex3]->GetType();
  (void)CheckAndConvertUtils::CheckTypeIdValid("x", x_type, valid_types1, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("weight", weight_type, valid_types1, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("global_tokens_per_expert_matrix", global_tokens_per_expert_matrix_type,
                                               valid_types2, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("max_output_size", max_output_size_type, valid_types2, prim_name);

  if (x_type != weight_type) {
    MS_EXCEPTION(TypeError) << "For '" << prim_name << "', the dtype of `x` should be the same as `weight`, but got "
                            << TypeIdToString(x_type) << " and " << TypeIdToString(weight_type);
  }

  return {x_type};
}

/*
std::vector<TypeId> All2allAllgatherGmmFuncImpl::InferType(const PrimitivePtr &primitive,
                                                           const InferInfoPtrList &input_infos) const {
  const std::set<TypeId> valid_types1{kNumberTypeBFloat16, kNumberTypeFloat16, kNumberTypeInt8};
  const std::set<TypeId> valid_types2{kNumberTypeInt32};
  const std::set<TypeId> valid_types3{kNumberTypeInt64, kNumberTypeFloat32};
  const std::set<TypeId> valid_types4{kNumberTypeBFloat16, kNumberTypeFloat16};
  const std::set<TypeId> valid_types5{kNumberTypeFloat32};

  const auto &prim_name = primitive->name();
  const auto &x_type = input_infos[kIndex0]->GetType();
  const auto &weight_type = input_infos[kIndex1]->GetType();
  const auto &bias_type = input_infos[kIndex2]->GetType();
  const auto &deqscale_type = input_infos[kIndex3]->GetType();
  const auto &residual_type = input_infos[kIndex4]->GetType();
  const auto &dequant_per_token_scale_type = input_infos[kIndex5]->GetType();
  const auto &global_tokens_per_expert_matrix_type = input_infos[kIndex6]->GetType();
  const auto &max_output_size_type = input_infos[kIndex7]->GetType();
  (void)CheckAndConvertUtils::CheckTypeIdValid("x", x_type, valid_types1, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("weight", weight_type, valid_types1, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("bias", bias_type, valid_types4, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("deqscale", deqscale_type, valid_types3, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("residual", residual_type, valid_types2, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("dequant_per_token_scale", dequant_per_token_scale_type, valid_types5,
                                               prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("global_tokens_per_expert_matrix", global_tokens_per_expert_matrix_type,
                                               valid_types2, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("max_output_size", max_output_size_type, valid_types2, prim_name);

  if (x_type != weight_type) {
    MS_EXCEPTION(TypeError) << "For '" << prim_name << "', the dtype of `x` should be the same as `weight`, but got "
                            << TypeIdToString(x_type) << " and " << TypeIdToString(weight_type);
  }

  return {x_type};
}*/
}  // namespace ops
}  // namespace mindspore