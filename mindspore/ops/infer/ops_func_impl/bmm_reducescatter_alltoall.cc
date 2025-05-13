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

#include "mindspore/ops/infer/ops_func_impl/bmm_reducescatter_alltoall.h"

#include <set>
#include <string>
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
ShapeArray BatchMatMulReduceScatterAlltoAllFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                                const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  // shard_type = 0 means the out is sharded on the 'H' dimension, the out.shape = (E, C, H/tp)
  // shard_type = 1 means the out is sharded on the 'C' dimension, the out.shape = (E, C/tp, H)
  auto shard_type = input_infos[kInputShardTypeIndex]->GetScalarValue<int64_t>();
  // the transpose_weight means whether need to transpose the weight when doing batch matmul
  // when weight.shape = (E/ep, H, M/tp), the transpose_weight = true, means need to transpose the weight
  // when weight.shape = (E/ep, M/tp, H), the transpose_weight = false, means don't need to transpose the weight
  auto transpose_weight = false;
  if (primitive->HasAttr("transpose_weight")) {
    transpose_weight = GetValue<bool>(primitive->GetAttr("transpose_weight"));
  }
  auto weight_hidden_dim = transpose_weight ? 1 : 2;
  auto weight_mtp_dim = transpose_weight ? 2 : 1;
  auto group_ep_worldsize = input_infos[kInputGroupEPWorldSizeIndex]->GetScalarValue<int64_t>().value_or(0);
  auto group_tp_worldsize = input_infos[kInputGroupTPWorldSizeIndex]->GetScalarValue<int64_t>().value_or(0);
  auto x_shape = input_infos[kInputXIndex]->GetShape();
  auto weight_shape = input_infos[kInputWeightIndex]->GetShape();
  MS_LOG(WARNING) << "WZB Debug InferShape, transpose_weight is " << transpose_weight;
  MS_LOG(WARNING) << "WZB Debug InferShape, weight_hidden_dim is " << weight_hidden_dim;
  MS_LOG(WARNING) << "WZB Debug InferShape, weight_mtp_dim is " << weight_mtp_dim;
  MS_LOG(WARNING) << "WZB Debug InferShape, group_ep_worldsize is " << group_ep_worldsize;
  MS_LOG(WARNING) << "WZB Debug InferShape, group_tp_worldsize is " << group_tp_worldsize;
  MS_LOG(WARNING) << "WZB Debug InferShape, x_shape is " << x_shape;
  MS_LOG(WARNING) << "WZB Debug InferShape, weight_shape is " << weight_shape;
  if (x_shape.size() != kIndex3 || weight_shape.size() != kIndex3) {
    MS_LOG(EXCEPTION) << op_name << ": The rank both of x and weight must be " << kIndex3 << ", but got "
                      << x_shape.size() << " and " << weight_shape.size();
  }
  if (group_ep_worldsize <= 0) {
    MS_LOG(EXCEPTION) << op_name << ": The group_ep_worldsize must be a positive integer, but got " << group_ep_worldsize;
  }
  if (group_tp_worldsize <= 0) {
    MS_LOG(EXCEPTION) << op_name << ": The group_tp_worldsize must be a positive integer, but got " << group_tp_worldsize;
  }
  if (x_shape[2] != weight_shape[weight_mtp_dim]) {
    MS_LOG(EXCEPTION) << op_name << ": The last dim of x and the mtp dim of weight must be equal, but got "
                      << x_shape[2] << " and " << weight_shape[weight_mtp_dim];
  }
  if (x_shape[0] != weight_shape[0]) {
    MS_LOG(EXCEPTION) << op_name << ": The first dim both of x and weight must be equal, but got " << x_shape[0]
                      << " and " << weight_shape[0];
  }
  MS_LOG(WARNING) << "WZB Debug InferShape, input_infos[kInputBiasIndex]->IsNone() is " << input_infos[kInputBiasIndex]->IsNone();
  int64_t last_out_dim = shard_type == 0 ? weight_shape[weight_hidden_dim] / group_tp_worldsize : weight_shape[weight_hidden_dim];
  if (!input_infos[kInputBiasIndex]->IsNone()) {
    auto bias_shape = input_infos[kInputBiasIndex]->GetShape();
    MS_LOG(WARNING) << "WZB Debug InferShape, bias_shape is " << bias_shape;
    ShapeVector expect_bias_shape_2dim{weight_shape[0], last_out_dim};
    ShapeVector expect_bias_shape_3dim{weight_shape[0], 1, last_out_dim};
    if (bias_shape != expect_bias_shape_2dim && bias_shape != expect_bias_shape_3dim) {
      MS_LOG(EXCEPTION) << op_name << ": The shape of input 'bias' must be " << expect_bias_shape_2dim << " or "
                        << expect_bias_shape_3dim << ", but got " << bias_shape;
    }
  }

  int64_t second_out_dim = shard_type == 0 ? x_shape[1] / group_ep_worldsize : x_shape[1] / (group_ep_worldsize * group_tp_worldsize);
  ShapeVector out_shape = {x_shape[0] * group_ep_worldsize, second_out_dim, last_out_dim};
  MS_LOG(WARNING) << "WZB Debug InferShape, out_shape is " << out_shape;
  return {out_shape};
}

std::vector<TypeId> BatchMatMulReduceScatterAlltoAllFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                        const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  auto x_type = input_infos[kInputXIndex]->GetType();
  auto weight_type = input_infos[kInputWeightIndex]->GetType();
  std::vector<TypeId> types;
  std::string input_name = "x, weight";
  (void)types.push_back(x_type);
  (void)types.push_back(weight_type);
  if (!input_infos[kInputBiasIndex]->IsNone()) {
    auto bias_type = input_infos[kInputBiasIndex]->GetType();
    (void)types.push_back(bias_type);
    input_name += ", bias";
  }
  const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeBFloat16};
  (void)CheckAndConvertUtils::CheckTypeIdValid("x", x_type, valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTypeIdsSame(input_name, types, op_name);
  return {x_type};
}
}  // namespace ops
}  // namespace mindspore
