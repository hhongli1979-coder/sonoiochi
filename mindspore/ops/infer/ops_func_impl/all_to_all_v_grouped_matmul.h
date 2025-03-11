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

#ifndef MINDSPORE_OPS_INFER_ALL_TO_ALL_V_GROUPED_MATMUL_H_
#define MINDSPORE_OPS_INFER_ALL_TO_ALL_V_GROUPED_MATMUL_H_

#include <memory>
#include <vector>
#include <utility>
#include <set>

#include "mindapi/base/types.h"
#include "ops/ops_func_impl/op_func_impl.h"
#include "infer/ops_func_impl/grouped_matmul.h"
#include "ops_utils/op_constants.h"

namespace mindspore {
namespace ops {
class OPS_API AllToAllVGroupedMatmulFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;

  TypeIdList InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;

  bool GeneralInferRegistered() const override { return true; }

  std::set<int64_t> GetValueDependArgIndices() const override {
    // TODO(jiaorui):
    return {};
  }

 private:
  ShapeVector InferGMMY(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const;
  ShapeVector InferMMY(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const;
  ShapeVector InferAllGatherOut(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const;
  ShapeVector InferAllToAllVOut(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const;
  struct Indexes {
    size_t gmm_x = 0;
    size_t gmm_weight = 1;
    size_t expert_token_num = 2;
    size_t mm_x = 3;
    size_t mm_weight = 4;
    size_t group = 5;
    size_t world_size = 6;
    size_t send_counts = 7;
    size_t recv_counts = 8;
    size_t transpose_gmm_weight = 9;
    size_t transpose_mm_weight = 10;
  } idxes_;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_OPS_INFER_ALL_TO_ALL_V_GROUPED_MATMUL_H_
