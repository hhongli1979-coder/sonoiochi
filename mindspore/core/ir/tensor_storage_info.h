/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_IR_TENSOR_STORAGE_INFO_H_
#define MINDSPORE_CORE_IR_TENSOR_STORAGE_INFO_H_

#include <memory>
#include <vector>
#include <string>

namespace mindspore {
struct TensorStorageInfo {
 public:
  TensorStorageInfo(std::vector<int64_t> new_shape, std::vector<int64_t> new_strides, std::vector<int64_t> ori_shape,
                    std::vector<int64_t> ori_strides, bool is_contiguous)
      : shape(std::move(new_shape)),
        strides(std::move(new_strides)),
        ori_shape(std::move(ori_shape)),
        ori_strides(std::move(ori_strides)),
        is_contiguous(is_contiguous) {}
  TensorStorageInfo(std::vector<int64_t> new_shape, std::vector<int64_t> new_strides, size_t new_storage_offset,
                    std::vector<int64_t> ori_shape, std::vector<int64_t> ori_strides, bool is_contiguous)
      : shape(std::move(new_shape)),
        strides(std::move(new_strides)),
        storage_offset(std::move(new_storage_offset)),
        ori_shape(std::move(ori_shape)),
        ori_strides(std::move(ori_strides)),
        is_contiguous(is_contiguous) {}
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
  size_t storage_offset{0};
  std::vector<int64_t> ori_shape;
  std::vector<int64_t> ori_strides;
  std::vector<int64_t> dst_device_shape;
  bool is_contiguous{false};
  std::string device_name;
  uint32_t device_id{0};
};
using TensorStorageInfoPtr = std::shared_ptr<TensorStorageInfo>;

}  // namespace mindspore
#endif  // MINDSPORE_CORE_IR_TENSOR_STORAGE_INFO_H_
