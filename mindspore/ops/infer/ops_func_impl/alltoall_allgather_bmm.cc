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

#include "mindspore/ops/infer/ops_func_impl/alltoall_allgather_bmm.h"

#include <set>
#include <string>
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
ShapeArray AlltoAllAllGatherBatchMatMulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                            const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  // shard_type = 0 means the x is sharded on the 'H' dimension, the x.shape = (E, C, H/tp)
  // shard_type = 1 means the x is sharded on the 'C' dimension, the x.shape = (E, C/tp, H)
  auto shard_type = input_infos[kInputShardTypeIndex]->GetScalarValue<int64_t>();
  // the transpose_weight means whether need to transpose the weight when doing batch matmul
  // when weight.shape = (E/ep, M/tp, H), the transpose_weight = true, means need to transpose the weight
  // when weight.shape = (E/ep, H, M/tp), the transpose_weight = false, means don't need to transpose the weight
  auto transpose_weight = false;
  if (primitive->HasAttr("transpose_weight")) {
    transpose_weight = GetValue<bool>(primitive->GetAttr("transpose_weight"));
  }
  auto weight_hidden_dim = transpose_weight ? 2 : 1;
  auto weight_mtp_dim = transpose_weight ? 1 : 2;
  auto group_ep_worldsize = input_infos[kInputGroupEPWorldSizeIndex]->GetScalarValue<int64_t>().value_or(0);
  auto group_tp_worldsize = input_infos[kInputGroupTPWorldSizeIndex]->GetScalarValue<int64_t>().value_or(0);
  auto need_allgather_out = input_infos[kInputNeedAllGatherOutIndex]->GetScalarValue<bool>().value_or(false);
  auto need_activation_feature = input_infos[kInputNeedActivationFeatureIndex]->GetScalarValue<bool>().value_or(false);
  auto x_shape = input_infos[kInputXIndex]->GetShape();
  auto weight_shape = input_infos[kInputWeightIndex]->GetShape();
  MS_LOG(WARNING) << "WZB Debug InferShape, transpose_weight is " << transpose_weight;
  MS_LOG(WARNING) << "WZB Debug InferShape, weight_hidden_dim is " << weight_hidden_dim;
  MS_LOG(WARNING) << "WZB Debug InferShape, weight_mtp_dim is " << weight_mtp_dim;
  MS_LOG(WARNING) << "WZB Debug InferShape, group_ep_worldsize is " << group_ep_worldsize;
  MS_LOG(WARNING) << "WZB Debug InferShape, group_tp_worldsize is " << group_tp_worldsize;
  MS_LOG(WARNING) << "WZB Debug InferShape, need_allgather_out is " << need_allgather_out;
  MS_LOG(WARNING) << "WZB Debug InferShape, need_activation_feature is " << need_activation_feature;
  MS_LOG(WARNING) << "WZB Debug InferShape, x_shape is " << x_shape;
  MS_LOG(WARNING) << "WZB Debug InferShape, weight_shape is " << weight_shape;
  if (x_shape.size() != kXWeightRank || weight_shape.size() != kXWeightRank) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the rank both of x and weight must be " << kXWeightRank << ", but got "
                      << x_shape.size() << " and " << weight_shape.size();
  }
  if (group_ep_worldsize <= 0) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the group_ep_worldsize must be a positive integer, but got "
                      << group_ep_worldsize;
  }
  if (group_tp_worldsize <= 0) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the group_tp_worldsize must be a positive integer, but got " << group_tp_worldsize;
  }
  if (x_shape[0] != group_ep_worldsize * weight_shape[0]) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the first dim of x and weight must be equal, but got " << x_shape[0] << " and "
                      << group_ep_worldsize * weight_shape[0];
  }
  int64_t last_x_dim = shard_type == 0 ? group_tp_worldsize * x_shape[2] : x_shape[2];
  if (last_x_dim != weight_shape[weight_hidden_dim]) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the last dim of x and the hidden dim of weight must be equal, but got "
                      << last_x_dim << " and " << weight_shape[weight_hidden_dim];
  }
  MS_LOG(WARNING) << "WZB Debug InferShape, input_infos[kInputBiasIndex]->IsNone() is " << input_infos[kInputBiasIndex]->IsNone();
  if (!input_infos[kInputBiasIndex]->IsNone()) {
    auto bias_shape = input_infos[kInputBiasIndex]->GetShape();
    MS_LOG(WARNING) << "WZB Debug InferShape, bias_shape is " << bias_shape;
    ShapeVector expect_bias_shape_2dim{weight_shape[0], weight_shape[weight_mtp_dim]};
    ShapeVector expect_bias_shape_3dim{weight_shape[0], 1, weight_shape[weight_mtp_dim]};
    if (bias_shape != expect_bias_shape_2dim && bias_shape != expect_bias_shape_3dim) {
      MS_LOG(EXCEPTION) << "For " << op_name << ", the shape of input 'bias' must be " << expect_bias_shape_2dim << " or "
                        << expect_bias_shape_3dim << ", but got " << bias_shape;
    }
  }

  ShapeArray output_shape_vec;
  int64_t output_dim_1 = shard_type == 0 ? group_ep_worldsize * x_shape[1] : group_ep_worldsize * group_tp_worldsize * x_shape[1];
  ShapeVector y1_shape = {weight_shape[0], output_dim_1, weight_shape[weight_mtp_dim]};
  output_shape_vec.push_back(y1_shape);
  MS_LOG(WARNING) << "WZB Debug InferShape, y1_shape is " << y1_shape;
  if (need_allgather_out) {
    ShapeVector y2_shape = {weight_shape[0], output_dim_1, last_x_dim};
    output_shape_vec.push_back(y2_shape);
    MS_LOG(WARNING) << "WZB Debug InferShape, y2_shape is " << y2_shape;
  }
  if (need_activation_feature) {
    ShapeVector y3_shape = {weight_shape[0], output_dim_1, weight_shape[weight_mtp_dim]};
    output_shape_vec.push_back(y3_shape);
    MS_LOG(WARNING) << "WZB Debug InferShape, y3_shape is " << y3_shape;
  }
  return output_shape_vec;
}

std::vector<TypeId> AlltoAllAllGatherBatchMatMulFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                    const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  auto x_type = input_infos[kInputXIndex]->GetType();
  auto weight_type = input_infos[kInputWeightIndex]->GetType();
  auto need_allgather_out = input_infos[kInputNeedAllGatherOutIndex]->GetScalarValue<bool>().value_or(false);
  auto need_activation_feature = input_infos[kInputNeedActivationFeatureIndex]->GetScalarValue<bool>().value_or(false);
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

  std::vector<TypeId> output_type_vec;
  output_type_vec.push_back(x_type);
  if (need_allgather_out) {
    output_type_vec.push_back(x_type);
  }
  if (need_activation_feature) {
    output_type_vec.push_back(x_type);
  }
  return output_type_vec;
}
}  // namespace ops
}  // namespace mindspore
