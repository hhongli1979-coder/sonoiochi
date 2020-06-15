/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_IR_TENSOR_OUT_H_
#define MINDSPORE_CCSRC_IR_TENSOR_OUT_H_

#include <utility>
#include <vector>
#include <memory>
#include "ir/dtype/type_id.h"

namespace mindspore {
#define MS_API __attribute__((visibility("default")))

// brief mindspore::tensor namespace
//
// A sub namespace in ME to support tensor related definition.
class Value;
namespace abstract {
class AbstractBase;
}
namespace tensor {
struct DeviceInfo;
class Tensor;

class MS_API MSTensor {
 public:

  MSTensor();

  MSTensor(TypeId data_type, const std::vector<int> &shape);

  MSTensor(const MSTensor &ms_tensor);
// todo minnie if need to deep copy
  MSTensor(std::shared_ptr<Tensor> tensor_impl);

  ~MSTensor() = default;

  MSTensor &operator=(const MSTensor &ms_tensor);

  bool operator==(const MSTensor &ms_tensor) const;

  TypeId data_type() const;

  TypeId set_data_type(const TypeId data_type);

  std::vector<int> shape() const;

  size_t set_shape(const std::vector<int> &shape);

  int DimensionSize(size_t index) const;

  int ElementsNum() const;

  std::size_t hash() const;

  bool operator==(const Value &other) const;

  size_t Size() const;

  void *MutableData() const;

  std::shared_ptr<Tensor> tensor_impl();

 protected:
  std::shared_ptr<Tensor> tensor_impl_ = nullptr;
};

}  // namespace tensor
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_IR_TENSOR_OUT_H_
