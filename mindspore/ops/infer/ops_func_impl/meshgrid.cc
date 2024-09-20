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

#include "infer/ops_func_impl/meshgrid.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "utils/check_convert_utils.h"
#include "op_def/op_enum.h"

namespace mindspore {
namespace ops {
ShapeArray MeshgridFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto &tensors = input_infos[kIndex0];
  auto indexing = input_infos.back()->GetScalarValue<int64_t>();

  ShapeArray input_shapes;
  Indexing indexing_imm = static_cast<Indexing>(indexing.value());;

  if (MS_LIKELY(tensors->IsSequence())) {
    auto elements = tensors->GetSequenceElements();
    std::transform(elements.begin(), elements.end(), std::back_inserter(input_shapes),
                    [](const InferInfoPtr &info) { return info->GetShape(); });
  } else {
    std::transform(input_infos.begin(), input_infos.end() - 1, std::back_inserter(input_shapes),
                   [](const InferInfoPtr &info) { return info->GetShape(); });
  }

  ShapeVector output_shapes;
  for (size_t i = 0; i < input_shapes.size(); ++i) {
    auto input_shape = input_shapes[i];
    // if (IsDynamicRank(input_shape)) {
    //   return {SizeToLong(input_shapes.size()), ShapeVector{abstract::TensorShape::kShapeRankAny}};
    // }
    (void)CheckAndConvertUtils::CheckInteger("Each input dims", SizeToLong(input_shape.size()), kEqual, 1,
                                             primitive->name());
    output_shapes.push_back(input_shape[kIndex0]);
  }

  const u_int MIN_SWAP_NUM = 2;
  if (indexing_imm == Indexing::XY && output_shapes.size() >= MIN_SWAP_NUM) {
    std::swap(output_shapes[kIndex0], output_shapes[kIndex1]);
  }
  return ShapeArray{input_shapes.size(), output_shapes};
}

std::vector<TypeId> MeshgridFuncImpl::InferType(const PrimitivePtr &primitive,
                                                const InferInfoPtrList &input_infos) const {
  u_int64_t output_num;
  auto &tensors = input_infos[kIndex0];
  if (MS_LIKELY(tensors->IsSequence())) {
    output_num = tensors->GetSequenceElements().size();
  } else {
    output_num = input_infos.size() - 1;
  }
  return std::vector<TypeId>{output_num, input_infos[kIndex0]->GetType()};
}

REGISTER_SIMPLE_INFER(kNameMeshgrid, MeshgridFuncImpl)

}  // namespace ops
}  // namespace mindspore
