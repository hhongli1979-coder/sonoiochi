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

#include "infer/ops_func_impl/mla_preprocess.h"
#include <set>
#include <string>
#include <utility>
#include "abstract/ops/primitive_infer_map.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/helper.h"
#include "include/api/data_type.h"

namespace mindspore {
namespace ops {
BaseShapePtr MlaPreprocessFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();
  auto ordinary_input_num = CheckAndConvertUtils::GetRemoveUMonadAbsNum(input_args);
  (void)CheckAndConvertUtils::CheckInteger("inputs num", SizeToLong(ordinary_input_num), kEqual,
                                           kMlaPreProcessInputsNum, op_name);
  auto input1_shape_ptr = input_args[kMlaPreprocessInput1Index]->GetShape();
  auto key_cache_shape_ptr = input_args[kMlaPreprocessKeyCacheIndex]->GetShape();
  auto wuk_ptr = input_args[kMlaPreprocessWukIndex]->GetShape();

  // isDynamicShape
  if (MS_UNLIKELY(IsDynamicRank(input1_shape_ptr->GetShapeVector())) ||
      MS_UNLIKELY(IsDynamicRank(key_cache_shape_ptr->GetShapeVector())) ||
      MS_UNLIKELY(IsDynamicRank(wuk_ptr->GetShapeVector()))) {
    MS_LOG(WARNING) << "dynamicRank\n";
    // 不能判断动态rank就返回kShapeRankAny， 会有性能影响
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  auto block_num = key_cache_shape_ptr->GetShapeVector()[0];
  MS_LOG(WARNING) << "block_num is " << block_num;
  auto block_size = key_cache_shape_ptr->GetShapeVector()[1];
  MS_LOG(WARNING) << "block_size is " << block_size;
  auto head_dim = key_cache_shape_ptr->GetShapeVector()[3];
  MS_LOG(WARNING) << "head_dim is " << head_dim;

  auto n = input1_shape_ptr->GetShapeVector()[0];
  MS_LOG(WARNING) << "n is " << n;
  auto head_num = wuk_ptr->GetShapeVector()[0];
  MS_LOG(WARNING) << "head_num " << head_num;

  // output_shapes = {{N, headNum * Q_HEADDIM}, {block_num, block_size, 1, head_dim}, {}, {}}
  // unknown 推导阶段是-1
  // 需要加个判断，如果head_num 或者 head_dim是 -1 有问题
  ShapeVector output0_shape{n, (head_num / 128), head_dim};
  ShapeVector output1_shape{block_num, block_size, 1, head_dim};
  ShapeVector output2_shape{};
  ShapeVector output3_shape{};
  MS_LOG(WARNING) << "shape set done";
  auto output0_shape_t = std::make_shared<abstract::TensorShape>(output0_shape);
  auto output1_shape_t = std::make_shared<abstract::TensorShape>(output1_shape);
  auto output2_shape_t = std::make_shared<abstract::TensorShape>(output2_shape);
  auto output3_shape_t = std::make_shared<abstract::TensorShape>(output3_shape);

  return std::make_shared<abstract::TupleShape>(abstract::BaseShapePtrList({output0_shape_t, output1_shape_t,
                                                                            output2_shape_t, output3_shape_t}));
}

TypePtr MlaPreprocessFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_LOG(WARNING) << "InferType begin";
  TypePtr input1_type = input_args[kMlaPreprocessInput1Index]->GetType();
  MS_LOG(WARNING) << "InferType end";
  return std::make_shared<Tuple>(std::vector<TypePtr>{input1_type, input1_type, input1_type, input1_type});
}
}  // namespace ops
}  // namespace mindspore
