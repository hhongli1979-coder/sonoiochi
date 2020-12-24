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

#include "c_ops/tensor_list_reserve.h"
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
void TensorListReserve::Init(const int element_dtype, const int shape_type) {
  this->set_element_dtype(element_dtype);
  this->set_shape_type(shape_type);
}

void TensorListReserve::set_element_dtype(const int element_dtype) { 
  this->AddAttr(kElement_dtype, MakeValue(element_dtype)); 
}

void TensorListReserve::set_shape_type(const int shape_type) { 
  this->AddAttr(kShapeType, MakeValue(shape_type)); 
}

int TensorListReserve::get_element_dtype() const {
  auto value_ptr = GetAttr(kElement_dtype);
  return GetValue<int>(value_ptr);
}

int TensorListReserve::get_shape_type() const {
  auto value_ptr = GetAttr(kShapeType);
  return GetValue<int>(value_ptr);
}

REGISTER_PRIMITIVE_C(kNameTensorListReserve, TensorListReserve);
}  // namespace mindspore