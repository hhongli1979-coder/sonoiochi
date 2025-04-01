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

#include "kernel/ascend/pyboost/customize/isin_tensor_tensor.h"

#include <cstdint>
#include <iterator>
#include <memory>
#include <algorithm>
#include <set>
#include <utility>
#include <functional>
#include <numeric>
#include <optional>
#include <vector>

#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "mindspore/ccsrc/pyboost/customize/empty_like.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
static const auto neg_one_value = std::make_shared<Int64Imm>(-1);
static const auto zero_value = std::make_shared<Int64Imm>(0);
static const auto one_value = std::make_shared<Int64Imm>(1);
static const auto false_value = std::make_shared<BoolImm>(false);
static const auto true_value = std::make_shared<BoolImm>(true);

int64_t GetTensorNum(const BaseTensorPtr &input) {
  const auto &shape = input->shape();
  auto num = std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
  return num;
}

template <typename T>
ValuePtr TransformFunc(const T &value) {
  return MakeValue<T>(value);
}

template <>
ValuePtr TransformFunc(const BaseTensorPtr &value) {
  return value;
}

template <typename T>
ValueTuplePtr MakeValueForTuple(const std::vector<T> &values) {
  std::vector<ValuePtr> elements;
  std::transform(values.begin(), values.end(), std::back_inserter(elements), TransformFunc<T>);
  return std::make_shared<ValueTuple>(elements);
}

BaseTensorPtr MakeBoolScalarTensor(bool value) { return std::make_shared<BaseTensor>(value); }

void CheckInputTypes(TypeId elements_type, TypeId test_elements_type) {
  const std::set<TypeId> valid_types{kNumberTypeUInt8, kNumberTypeInt8,    kNumberTypeInt16,   kNumberTypeInt32,
                                     kNumberTypeInt64, kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
  auto IsValidType = [&valid_types](TypeId type_id) { return valid_types.find(type_id) != valid_types.end(); };
  if (!(IsValidType(elements_type) && IsValidType(test_elements_type))) {
    MS_EXCEPTION(TypeError)
      << "For sorting-based algorithm of 'IsInTensorTensor', the type of elements and test_elements should be one of "
         "[uint8, int8, int16, int32, int64, float16, float32, bfloat16], but got elements' type "
      << TypeIdToString(elements_type) << " and test_elements' type " << TypeIdToString(test_elements_type);
  }
}

BaseTensorPtr Ravel(const BaseTensorPtr &input) {
  static const auto view_shape = MakeValueForTuple<int64_t>(std::vector<int64_t>{-1});
  return view(contiguous(input), view_shape);
}

BaseTensorPtr EmptyLike(const BaseTensorPtr &input, std::optional<TypeId> type_id = std::nullopt) {
  static const auto device_name = "Ascend";
  return EmptyLikeCall(input, type_id, device_name);
}

BaseTensorPtr Cat(const std::vector<BaseTensorPtr> &tensors, int64_t dim = 0) {
  const auto &dim_value_ptr = std::make_shared<Int64Imm>(dim);
  auto tensor_tuple_ptr = MakeValueForTuple<BaseTensorPtr>(tensors);
  return concat(tensor_tuple_ptr, dim_value_ptr);
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> ComputeShapeAndStrides(const BaseTensorPtr &input) {
  // assume the input tensor is contiguous
  auto shape = input->shape();
  std::vector<int64_t> strides(shape.size(), 1);
  for (size_t i = shape.size() - 1; i > 0; --i) {
    strides[i - 1] = strides[i] * shape[i];
  }
  return {std::move(shape), std::move(strides)};
}

BaseTensorPtr ApplySelect(const BaseTensorPtr &self, int64_t dim, int64_t index) {
  // assume the self tensor is contiguous
  auto [shape, strides] = ComputeShapeAndStrides(self);
  dim = dim < 0 ? dim + SizeToLong(shape.size()) : dim;
  index = index < 0 ? index + shape[dim] : index;
  // as_strided
  auto storage_offset = 0 + index * strides[dim];
  shape.erase(shape.begin() + dim);
  strides.erase(strides.begin() + dim);
  return as_strided(self, MakeValueForTuple<int64_t>(shape), MakeValueForTuple<int64_t>(strides),
                    std::make_shared<Int64Imm>(storage_offset));
}

void InplaceIndexPut(const tensor::BaseTensorPtr &self, int64_t index, bool value) {
  auto real_out = ApplySelect(self, 0, index);
  (void)inplace_copy(real_out, MakeBoolScalarTensor(value));
}

void IsInDefaultKernel(const BaseTensorPtr &elements, const BaseTensorPtr &test_elements, const BoolImmPtr &invert,
                       const BaseTensorPtr &out) {
  const auto &elements_shape = elements->shape();
  auto elements_dim = elements_shape.size();
  std::vector<int64_t> bc_shape(elements_dim, 1);
  bc_shape.push_back(-1);
  const auto &view_shape = MakeValueForTuple<int64_t>(bc_shape);
  auto view_test_elements = view(test_elements, view_shape);

  const auto &dim = neg_one_value;
  auto unsqueeze_elements = expand_dims(elements, dim);

  BaseTensorPtr real_out;
  static const auto dims = MakeValueForTuple<int64_t>(std::vector<int64_t>{-1});
  const auto &keep_dims = false_value;
  auto invert_value = GetValue<bool>(invert);
  if (invert_value) {
    auto compare_result = not_equal(unsqueeze_elements, view_test_elements);
    real_out = reduce_all(compare_result, dims, keep_dims);
  } else {
    auto compare_result = equal(unsqueeze_elements, view_test_elements);
    real_out = reduce_any(compare_result, dims, keep_dims);
  }
  (void)inplace_copy(out, real_out);
}

// Sorting-based algorithm for isin(); used when the number of test elements is large.
void IsInSorting(const BaseTensorPtr &elements, const BaseTensorPtr &test_elements, const BoolImmPtr &assume_unique,
                 const BoolImmPtr &invert, const BaseTensorPtr &out) {
  CheckInputTypes(elements->data_type(), test_elements->data_type());
  // 1. Concatenate unique elements with unique test elements in 1D form. If
  //    assume_unique is true, skip calls to unique().
  auto assume_unique_value = GetValue<bool>(assume_unique);
  BaseTensorPtr elements_flat;
  BaseTensorPtr test_elements_flat;
  BaseTensorPtr unique_order;
  if (assume_unique_value) {
    elements_flat = Ravel(elements);
    test_elements_flat = Ravel(test_elements);
  } else {
    std::tie(elements_flat, unique_order) = inner_unique(elements, false_value, true_value);
    std::tie(test_elements_flat, std::ignore) = inner_unique(test_elements, false_value, false_value);
  }

  // 2. Stable sort all elements, maintaining order indices to reverse the
  //    operation. Stable sort is necessary to keep elements before test
  //    elements within the sorted list.
  auto all_elements = Cat({elements_flat, test_elements_flat});
  BaseTensorPtr sorted_elements;
  BaseTensorPtr sorted_order;
  std::tie(sorted_elements, sorted_order) = sort_ext(all_elements, zero_value, false_value, true_value);

  // 3. Create a mask for locations of adjacent duplicate values within the
  //    sorted list. Duplicate values are in both elements and test elements.
  auto duplicate_mask = EmptyLike(sorted_elements, kNumberTypeBool);
  auto sorted_except_first_end = std::make_shared<Int64Imm>(sorted_elements->shape().at(kIndex0));
  auto sorted_except_first = slice_ext(sorted_elements, zero_value, one_value, sorted_except_first_end, one_value);
  auto sorted_except_last = slice_ext(sorted_elements, zero_value, zero_value, neg_one_value, one_value);
  auto invert_value = GetValue<bool>(invert);
  BaseTensorPtr duplicate_mask_except_first;
  if (invert_value) {
    duplicate_mask_except_first = not_equal(sorted_except_first, sorted_except_last);
  } else {
    duplicate_mask_except_first = equal(sorted_except_first, sorted_except_last);
  }
  (void)inplace_copy(slice_ext(duplicate_mask, zero_value, zero_value, neg_one_value, one_value),
                     duplicate_mask_except_first);
  InplaceIndexPut(duplicate_mask, -1, invert_value);

  // 4. Reorder the mask to match the pre-sorted elements order.
  auto mask = EmptyLike(duplicate_mask);
  (void)inplace_index_copy(mask, zero_value, sorted_order, duplicate_mask);

  // 5. Index the mask to match the pre-unique elements order. If
  //    assume_unique is true, just take the first N items of the mask,
  //    where N is the original number of elements.
  BaseTensorPtr real_out;
  if (assume_unique_value) {
    auto end = std::make_shared<Int64Imm>(GetTensorNum(elements));
    real_out = view_as(slice_ext(mask, zero_value, zero_value, end, one_value), out);
  } else {
    real_out = inner_index(mask, MakeValueForTuple<BaseTensorPtr>({unique_order}));
  }
  (void)inplace_copy(out, real_out);
}

bool IsSortingNeed(const BaseTensorPtr &elements, const BaseTensorPtr &test_elements) {
  auto element_num = GetTensorNum(elements);
  auto threshold_num = static_cast<int64_t>(10.0f * std::pow(static_cast<double>(element_num), 0.145));
  auto test_elements_num = GetTensorNum(test_elements);
  return test_elements_num >= threshold_num;
}

void IsInTensorTensorOutImpl(const BaseTensorPtr &elements, const BaseTensorPtr &test_elements,
                             const BoolImmPtr &assume_unique, const BoolImmPtr &invert, const BaseTensorPtr &out) {
  if (GetTensorNum(elements) == 0) {
    return;
  }

  // Heuristic taken from numpy's implementation.
  // See https://github.com/numpy/numpy/blob/fb215c76967739268de71aa4bda55dd1b062bc2e/numpy/lib/arraysetops.py#L575
  if (!IsSortingNeed(elements, test_elements)) {
    const ScalarPtr &invert_scalar = invert;
    (void)inplace_fill_scalar(out, invert_scalar);
    IsInDefaultKernel(elements, test_elements, invert, out);
  } else {
    IsInSorting(elements, test_elements, assume_unique, invert, out);
  }
}
}  // namespace
void IsInTensorTensorAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &elements,
                                     const BaseTensorPtr &test_elements, const BoolImmPtr &assume_unique,
                                     const BoolImmPtr &invert) {
  auto out = EmptyLike(elements, kNumberTypeBool);
  op->set_outputs({out});
  IsInTensorTensorOutImpl(elements, test_elements, assume_unique, invert, out);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
