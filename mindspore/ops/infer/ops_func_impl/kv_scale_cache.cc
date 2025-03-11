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
#include <string>
#include <algorithm>
#include "infer/ops_func_impl/kv_scale_cache.h"
#include <utility>
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr KvScaleCacheFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();

  auto key_scale_shape_ptr = input_args[KvScaleCacheInputKeyScaleIndex]->GetShape();
  auto value_scale_shape_ptr = input_args[KvScaleCacheInputValueScaleIndex]->GetShape();
  if (MS_UNLIKELY(IsDynamicRank(key_scale_shape_ptr->GetShapeVector()))) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }
  auto batch_valid_shape_ptr = input_args[KvScaleCacheInputBatchVaildLengthIndex]->GetShape();
  if (MS_UNLIKELY(IsDynamicRank(batch_valid_shape_ptr->GetShapeVector()))) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }
  // 0. input shape ??
  // const size_t batch_valid_size = batch_valid_shape_ptr.size();
  // MS_CHECK_VALUE(batch_valid_size != 0,
  //                CheckAndConvertUtils::FormatCheckIntegerMsg("batch_valid_size", SizeToLong(batch_valid_size), kNotEqual, 0, primitive));
  // MS_CHECK_VALUE(
  //   !key_scale_shape_ptr.empty() || !value_scale_shape_ptr.empty(),
  //   CheckAndConvertUtils::FormatCommMsg("For 'KvScaleCache', key_scale or value_scale can not be empty."));
  // constexpr auto x_rank = 2;
  // MS_CHECK_VALUE(key_scale_shape_ptr.size() == x_rank, CheckAndConvertUtils::FormatCheckIntegerMsg("x_rank", SizeToLong(key_scale_shape_ptr.size()), kEqual, SizeToLong(x_rank), primitive));
  // MS_CHECK_VALUE(value_scale_shape_ptr.size() == x_rank, CheckAndConvertUtils::FormatCheckIntegerMsg("x_rank", SizeToLong(value_scale_shape_ptr.size()), kEqual, SizeToLong(x_rank), primitive));

  // key_scale_shape == value_scale_shape 动态
  // if (MS_LIKELY(!IsDynamicShape(key_scale_shape_ptr->GetShapeVector()) && !IsDynamicShape(value_scale_shape_ptr->GetShapeVector()))) {
  //   MS_CHECK_VALUE(key_scale_shape_ptr == value_scale_shape_ptr,
  //                  CheckAndConvertUtils::FormatCheckMsg("k_scale and v_scale shape equal", key_scale_shape_ptr, kEqual, value_scale_shape_ptr, primitive));
  // }

  auto key_scale_cache_shape_ptr = input_args[KvScaleCacheInputKeyValueScaleCacheIndex]->GetShape();
  const size_t max_seqlens = key_scale_cache_shape_ptr->GetShapeVector()[2];
  const size_t max_batch_size = key_scale_cache_shape_ptr->GetShapeVector()[1];
  MS_CHECK_VALUE(max_seqlens != 0,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("max_seqlens", SizeToLong(max_seqlens), kNotEqual, 0, primitive));
  MS_CHECK_VALUE(max_batch_size != 0,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("max_batch_size", SizeToLong(max_batch_size), kNotEqual, 0, primitive));

  // 1. max_seqlens约束: max of (batch_valid_length)
  auto max_element_ptr = std::max_element(std::begin(batch_valid_shape_ptr->GetShapeVector()), std::end(batch_valid_shape_ptr->GetShapeVector()));
  long max_value = *max_element_ptr;
  if (max_value > static_cast<long>(max_seqlens)) {
    MS_LOG(EXCEPTION) << "The kv_scale_cache_size is out of max_seqlens! ";
  }
  // 2. max_batch_size 约束: size of (batch_valid_length)
  size_t batch_size = batch_valid_shape_ptr->GetShapeVector().size();
  if (batch_size > max_batch_size) {
    MS_LOG(EXCEPTION) << "The batch_size is out of max_batch_size! ";
  }
  //3.  decode-shape: (b,s) -- b >= real batch_size
  bool is_prefill = GetScalarValue<bool>(input_args[KvScaleCacheInputIsPreFillIndex]->GetValue()).value();
  size_t decode_batch = key_scale_shape_ptr->GetShapeVector()[0];
  if (is_prefill == false && decode_batch < batch_size){
    MS_EXCEPTION(ValueError) << "For '" << "KvScaleCache-decode:"
                             << "', the size of 'decode_batch' must >= 'batch_size',"
                                << " but got "  << decode_batch << " smaller than "
                                << batch_size << ".";
    MS_LOG(EXCEPTION) << "The batch_size is wrong! ";
  }

  auto shape_element = key_scale_cache_shape_ptr->cast<abstract::ShapePtr>();
  return shape_element;  // output shape
}

TypePtr KvScaleCacheFuncImpl::InferType(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  const std::set valid_types = {kFloat32};
  auto op_name = primitive->name();
  std::map<std::string, TypePtr> types;

  (void)types.emplace("key_scale", input_args[KvScaleCacheInputKeyScaleIndex]->GetType());
  (void)types.emplace("value_scale", input_args[KvScaleCacheInputValueScaleIndex]->GetType());
  (void)types.emplace("key_value_scale_cache", input_args[KvScaleCacheInputKeyValueScaleCacheIndex]->GetType());
  auto type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);

  auto bvl_type = input_args[KvScaleCacheInputBatchVaildLengthIndex]->GetType();
  const std::set int32_valid_types = {kInt32};
  std::map<std::string, TypePtr> int32_types;
  (void)int32_types.emplace("batch_valid_length", bvl_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(int32_types, int32_valid_types, op_name);

  return type;  // output type
}
}  // namespace ops
}  // namespace mindspore
