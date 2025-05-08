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
#include <string>
#include <algorithm>
#include "infer/ops_func_impl/kv_scale_cache.h"
#include <utility>
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "utils/convert_utils_base.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr KvScaleCacheFuncImpl::InferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();

  auto key_scale_shape_ptr = input_args[KvScaleCacheInputKeyScaleIndex]->GetShape();
  auto value_scale_shape_ptr = input_args[KvScaleCacheInputValueScaleIndex]->GetShape();
  MS_EXCEPTION_IF_NULL(key_scale_shape_ptr);
  MS_EXCEPTION_IF_NULL(value_scale_shape_ptr);

  const int64_t input_num_dims = 2;
  MS_CHECK_VALUE(key_scale_shape_ptr->GetShapeVector().size() == input_num_dims,
  CheckAndConvertUtils::FormatCheckIntegerMsg("rank of kscale",
  SizeToLong(key_scale_shape_ptr->GetShapeVector().size()), kEqual, input_num_dims, primitive));
  MS_CHECK_VALUE(value_scale_shape_ptr->GetShapeVector().size() == input_num_dims,
  CheckAndConvertUtils::FormatCheckIntegerMsg("rank of vscale",
  SizeToLong(value_scale_shape_ptr->GetShapeVector().size()), kEqual, input_num_dims, primitive));

  auto key_scale_cache_shape_ptr = input_args[KvScaleCacheInputKeyValueScaleCacheIndex]->GetShape();
  MS_EXCEPTION_IF_NULL(key_scale_cache_shape_ptr);
  const size_t key_scale_cache_dim = key_scale_cache_shape_ptr->GetShapeVector()[0];
  const size_t max_batch_size = key_scale_cache_shape_ptr->GetShapeVector()[1];
  const size_t max_seqlens = key_scale_cache_shape_ptr->GetShapeVector()[2];

  auto batch_valid_shape_ptr = input_args[KvScaleCacheInputBatchVaildLengthIndex]->GetShape();
  const size_t batch_valid_size = batch_valid_shape_ptr->GetShapeVector().size();
  MS_CHECK_VALUE(batch_valid_size != 0,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("batch_valid_size", SizeToLong(batch_valid_size),
                 kNotEqual, 0, primitive));
  // max_batch_size 约束: size of (batch_valid_length)
  if (batch_valid_size > max_batch_size) {
    MS_LOG(EXCEPTION) << "The batch_size is out of max_batch_size";
  }
  MS_CHECK_VALUE(key_scale_cache_dim == input_num_dims, CheckAndConvertUtils::FormatCheckIntegerMsg("key_scale_cache_dim",
  SizeToLong(key_scale_cache_dim), kEqual, 2, primitive));
  MS_CHECK_VALUE(max_batch_size != 0, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                        "max_batch_size", SizeToLong(max_batch_size), kNotEqual, 0, primitive));
  MS_CHECK_VALUE(max_seqlens != 0, CheckAndConvertUtils::FormatCheckIntegerMsg("max_seqlens", SizeToLong(max_seqlens),
                                                                               kNotEqual, 0, primitive));
  // max_seqlens约束: max seqlens of (batch_valid_length)
  auto max_element_ptr = std::max_element(std::begin(batch_valid_shape_ptr->GetShapeVector()),
                                          std::end(batch_valid_shape_ptr->GetShapeVector()));
  long max_value = *max_element_ptr;
  if (max_value > static_cast<long>(max_seqlens)) {
    MS_LOG(EXCEPTION) << "The seqlens is out of max_seqlens restriction";
  }
  // decode-check
  auto cache_mode = GetScalarValue<int64_t>(input_args[KvScaleCacheInputIsPreFillIndex]->GetValue()).value();
  size_t decode_batch = key_scale_shape_ptr->GetShapeVector()[0];
  size_t seqlens = key_scale_shape_ptr->GetShapeVector()[1];

  if (cache_mode != 0 && cache_mode != 1 && cache_mode != -1){
    MS_LOG(EXCEPTION) << "this cache_mode is not supported";
  }
  if (cache_mode == 0) {
    MS_CHECK_VALUE((decode_batch >= batch_valid_size) && (seqlens == 1),
                 CheckAndConvertUtils::FormatCommMsg(
                   "For '", op_name,
                   "', decode_batch must be more than or equal to batch_valid_size, seqlens must be 1"
                  ));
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
