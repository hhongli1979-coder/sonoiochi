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

#include "view/unfold_strides_calc.h"
#include "view/imag_view_strides_calc.h"
#include <memory>
#include <set>
#include "view/real_view_strides_calc.h"
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {

TensorStorageInfoPtr UnfoldBasicTypeCalc(const tensor::TensorPtr &input_tensor,
                                     const int64_t dimension,
                                     const int64_t size,
                                     const int64_t step) {
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto original_tensor_info = GetOldTensorInfo(input_tensor);
  MS_EXCEPTION_IF_NULL(original_tensor_info);

  auto tensor_shape = original_tensor_info->old_shape;
  auto tensor_stride = original_tensor_info->old_strides;
  auto tensor_offset = original_tensor_info->old_offset;
  const int64_t tensor_dim = static_cast<int64_t>(tensor_shape.size());

  if (dimension < 0 || dimension >= tensor_dim) {
    MS_EXCEPTION(ValueError) << "Dimension out of range.";
  }
  if (size <= 0 || step <= 0) {
    MS_EXCEPTION(ValueError) << "Size or step must be positive.";
  }

  const int64_t new_dim = tensor_dim + 1;
  std::vector<int64_t> new_shape(new_dim);  
  std::vector<int64_t> new_strides(new_dim);

  new_shape[new_dim - 1] = size;
  new_strides[new_dim - 1] = tensor_stride[dimension];

  for (int64_t d = 0; d < tensor_dim; ++d) {
    int64_t dim_size = tensor_shape[d];
    int64_t dim_strides = tensor_stride[d];

    if (d == dimension) {
        if (dim_size < size) {
            MS_EXCEPTION(ValueError) << "Size too large for this dimension, the size is " << size 
                                     << " but the dimension length is " << dim_size << ".";
        }
        new_shape[d] = (dim_size - size) / step + 1;
        new_strides[d] = step * dim_strides;
    } else {
        new_shape[d] = dim_size;
        new_strides[d] = dim_strides;
    }
  }
  bool is_contiguous = IsContiguous(new_shape, new_strides);
  return std::make_shared<TensorStorageInfo>(new_shape, new_strides, tensor_offset, tensor_shape, tensor_stride,
                                              is_contiguous);
}

}  // namespace mindspore::ops
