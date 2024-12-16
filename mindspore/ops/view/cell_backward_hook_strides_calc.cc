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

#include <vector>
#include <memory>
#include "view/cell_backward_hook_strides_calc.h"

namespace mindspore::ops {

TensorStorageInfoPtrList CellBackwardHookCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  std::vector<TensorStorageInfoPtr> storage_info_list;

  for (size_t i = 0; i < inputs.size(); i++) {
    const auto &input = inputs[i];
    if (!input->isa<tensor::BaseTensor>()) {
      MS_LOG(EXCEPTION) << "For [" << prim->GetAttr("name") << "], the input at position " << i << "is not tensor";
    }

    const auto input_tensor = input->cast<tensor::BaseTensorPtr>();
    auto storage_info = input_tensor->storage_info();
    if (storage_info == nullptr) {
      const auto &old_shape = input_tensor->shape();
      const auto &old_strides = GetOriStrides(old_shape);
      storage_info = std::make_shared<TensorStorageInfo>(old_shape, old_strides, old_shape, old_strides,
                                                         IsContiguous(old_shape, old_strides));
    }

    (void)storage_info_list.emplace_back(storage_info);
  }
  return storage_info_list;
}
}  // namespace mindspore::ops
