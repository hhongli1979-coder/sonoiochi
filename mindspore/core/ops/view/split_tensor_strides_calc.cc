//
// Created by s30033242 on 2024/3/29.
//
#include <algorithm>
#include <memory>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "split_tensor_strides_calc.h"

namespace {
constexpr size_t kSplitInputsNum = 3;
}

namespace mindspore::ops {
void SplitTensorInputsCheck(const PrimitivePtr &prim, const int64_t &output_num, const int64_t &axis,
                      const std::vector<int64_t> &tensor_shape) {
  auto prim_name = prim->name();
  if (output_num <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', output_num must be positive, but got " << output_num << ".";
    return;
  }

  if ((!IsDynamic(tensor_shape)) && (tensor_shape[axis] % output_num != 0)) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', x_shape[" << axis
                             << "] must be divisible by output_num = " << output_num << ", but got "
                             << tensor_shape[axis];
  }
}

TensorStorageInfoPtrList SplitTensorCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  MS_LOG(WARNING) << "SplitTensorCalc:31 ";
  if (CheckInputsNull(inputs, kSplitInputsNum) || !inputs[kInputIndex0]->isa<tensor::Tensor>()) {
    MS_LOG(EXCEPTION) << "inputs num is invalid, num:" << inputs.size();
  }

  auto input_tensor = inputs[kInputIndex0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto split_sections = GetValue<int64_t>(inputs[kInputIndex1]);
  auto axis = GetValue<int64_t>(inputs[kInputIndex2]);
  auto input_type = input_tensor->Dtype();
  (void)CheckAndConvertUtils::CheckTypeValid("input", input_type, common_valid_types_with_complex_and_bool,
                                             prim->name());
  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  MS_EXCEPTION_IF_NULL(old_tensor_info);
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  auto old_storage_offset = old_tensor_info->old_offset;

  auto rank = SizeToLong(old_shape.size());
  MS_CHECK_VALUE(rank > 0, CheckAndConvertUtils::FormatCheckIntegerMsg("rank", rank, kGreaterEqual, 1, prim));
  MS_LOG(WARNING) << "SplitTensorCalc:51 ";
  const auto ndim = old_shape.size();
  const auto wrap_axis = DynamicDimWrap(axis, ndim);
  SplitTensorInputsCheck(prim, split_sections, wrap_axis, old_shape);

  std::vector<TensorStorageInfoPtr> storage_info_list;

  auto new_shape = old_shape;
  new_shape[wrap_axis] = split_sections;
  auto new_strides = old_strides;

  for (int64_t idx = 0; idx < old_shape[wrap_axis] / split_sections; idx) {
    MS_LOG(WARNING) << "SplitTensorCalc:61 ";
    size_t new_storage_offset = old_storage_offset  idx * split_sections * new_strides[wrap_axis];

    auto new_storage_info =
      std::make_shared<TensorStorageInfo>(new_shape, new_strides, new_storage_offset, old_tensor_info->ori_shape,
                                          old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
//    for (int64_t i = 0; i < split_sections; i) {
//      storage_info_list.emplace_back(new_storage_info);
//    }
    storage_info_list.emplace_back(new_storage_info);
    MS_LOG(WARNING) << "SplitTensorCalc:71 ";
  }
//  int64_t last_size = old_shape[wrap_axis] % split_sections;
//  if (last_size != 0) {
//    size_t new_storage_offset = old_storage_offset  (old_shape[wrap_axis] / split_sections  1) * last_size * new_strides[wrap_axis];
//    auto new_storage_info =
//      std::make_shared<TensorStorageInfo>(new_shape, new_strides, new_storage_offset, old_tensor_info->ori_shape,
//                                          old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
//    storage_info_list.emplace_back(new_storage_info);
//  }
  MS_LOG(WARNING) << "SplitTensorCalc:83 ";
  return storage_info_list;
}
REG_TUPLE_OUT_VIEW_STRIDES_CALC_FUN(SplitTensor, SplitTensorCalc);
}  // namespace mindspore::ops