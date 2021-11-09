/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_utils.h"

namespace mindspore {
namespace dataset {

template <typename T>
Status TensorOperation(const std::shared_ptr<Tensor> input, const std::shared_ptr<Tensor> other,
                       std::shared_ptr<Tensor> *output, std::string operation) {
  auto type = input->type();
  auto x1_iter = input->begin<T>();
  auto x2_iter = other->begin<T>();
  auto out_itr = (*output)->begin<T>();
  auto out_end = (*output)->end<T>();
  for (; out_itr != out_end; ++x1_iter, ++x2_iter, ++out_itr) {
    if (operation == "add") {
      *out_itr = static_cast<T>(*x1_iter + *x2_iter);
    } else if (operation == "sub") {
      if (type == DataType::DE_UINT8 || type == DataType::DE_UINT16 || type == DataType::DE_UINT32 ||
          type == DataType::DE_UINT64) {
        if (*x1_iter < *x2_iter) {
          RETURN_STATUS_UNEXPECTED(
            "Sub: When the tensor type is uint, values in input tensor should be greater than other, but got: " +
            std::to_string(*input_iter) + " and " + std::to_string(*other_iter));
        }
      }
      *out_itr = static_cast<T>(*x1_iter - *x2_iter);
    } else if (operation == "mul") {
      *out_itr = static_cast<T>((*x1_iter) * (*x2_iter));
    } else if (operation == "div") {
      *out_itr = static_cast<T>(*x1_iter / *x2_iter);
    } else {
      RETURN_STATUS_UNEXPECTED("Operations supported include 'add', 'sub', 'mul' and 'div', but got: " + operation);
    }
  }
  return Status::OK();
}

Status BoolTensorOperation(const std::shared_ptr<Tensor> input, const std::shared_ptr<Tensor> other,
                           std::shared_ptr<Tensor> *output, const std::string &operation) {
  auto x1_iter = input->begin<bool>();
  auto x2_iter = other->begin<bool>();
  auto out_itr = (*output)->begin<bool>();
  auto out_end = (*output)->end<bool>();
  for (; out_itr != out_end; ++x1_iter, ++x2_iter, ++out_itr) {
    auto x1_to_int = static_cast<int64_t>(*x1_iter);
    auto x2_to_int = static_cast<int64_t>(*x2_iter);
    if (operation == "add") {
      *out_itr = static_cast<bool>(x1_to_int + x2_to_int);
    } else if (operation == "sub") {
      *out_itr = static_cast<bool>(x1_to_int - x2_to_int);
    } else if (operation == "mul") {
      *out_itr = static_cast<bool>(x1_to_int && x2_to_int);
    } else if (operation == "div") {
      CHECK_FAIL_RETURN_UNEXPECTED(
        other_to_int != 0,
        "Div: when the tensor type is boolean, the divisor cannot be false, but got: " + std::to_string(*other_iter));
      *out_itr = static_cast<bool>(x1_to_int / x2_to_int);
    } else {
      RETURN_STATUS_UNEXPECTED("Operations supported include 'add', 'sub', 'mul' and 'div', but got: " + operation);
    }
  }
  return Status::OK();
}

Status UintTensorOperation(const std::shared_ptr<Tensor> input, const std::shared_ptr<Tensor> other,
                           std::shared_ptr<Tensor> *output, const std::string &operation) {
  auto type = input->type();
  if (type == DataType::DE_UINT8) {
    return TensorOperation<uint8_t>(input, other, output, operation);
  } else if (type == DataType::DE_UINT16) {
    return TensorOperation<uint16_t>(input, other, output, operation);
  } else if (type == DataType::DE_UINT32) {
    return TensorOperation<uint32_t>(input, other, output, operation);
  } else if (type == DataType::DE_UINT64) {
    return TensorOperation<uint64_t>(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED(
      "Tensor types supported include 'uint8_t', 'uint16_t', 'uint32_t' and 'uint64_t', but got: " + type.ToString());
  }
}

Status IntTensorOperation(const std::shared_ptr<Tensor> input, const std::shared_ptr<Tensor> other,
                          std::shared_ptr<Tensor> *output, const std::string &operation) {
  auto type = input->type();
  if (type == DataType::DE_INT8) {
    return TensorOperation<int8_t>(input, other, output, operation);
  } else if (type == DataType::DE_INT16) {
    return TensorOperation<int16_t>(input, other, output, operation);
  } else if (type == DataType::DE_INT32) {
    return TensorOperation<int32_t>(input, other, output, operation);
  } else if (type == DataType::DE_INT64) {
    return TensorOperation<int64_t>(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED("Tensor types supported include 'int8_t', 'int16_t', 'int32_t' and 'int64_t', but got: " +
                             type.ToString());
  }
}

Status FloatTensorOperation(const std::shared_ptr<Tensor> input, const std::shared_ptr<Tensor> other,
                            std::shared_ptr<Tensor> *output, const std::string &operation) {
  auto type = input->type();
  if (type == DataType::DE_FLOAT16) {
    return TensorOperation<float16>(input, other, output, operation);
  } else if (type == DataType::DE_FLOAT32) {
    return TensorOperation<float>(input, other, output, operation);
  } else if (type == DataType::DE_FLOAT64) {
    return TensorOperation<double>(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED("Tensor types supported include 'float16', 'float32' and 'double', but got: " +
                             type.ToString());
  }
}

Status Add(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
           std::shared_ptr<Tensor> *output) {
  // The two tensors should have same shape and type.
  if (input->shape() != other->shape()) {
    RETURN_STATUS_UNEXPECTED("Add: tensor shape of input and other should be the same, but got: " +
                             input->shape().ToString() + " and " + other->shape().ToString());
  }
  if (input->type() != other->type()) {
    RETURN_STATUS_UNEXPECTED("Add: tensor data type of input and other should be the same, but got: " +
                             input->type().ToString() + " and " + other->type().ToString());
  }
  Tensor::CreateEmpty(input->shape(), input->type(), output);
  auto type = input->type();
  std::string operation = "add";
  if (type == DataType::DE_BOOL) {
    return BoolTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_INT8 || type == DataType::DE_INT16 || type == DataType::DE_INT32 ||
             type == DataType::DE_INT64) {
    return IntTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_UINT8 || type == DataType::DE_UINT16 || type == DataType::DE_UINT32 ||
             type == DataType::DE_UINT64) {
    return UintTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_FLOAT16 || type == DataType::DE_FLOAT32 || type == DataType::DE_FLOAT64) {
    return FloatTensorOperation(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED("Add: tensor type not supported.");
  }
}

Status Sub(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
           std::shared_ptr<Tensor> *output) {
  // The two tensors should have same shape and type.
  if (input->shape() != other->shape()) {
    RETURN_STATUS_UNEXPECTED("Sub: tensor shape of input and other should be the same, but got: " +
                             input->shape().ToString() + " and " + other->shape().ToString());
  }
  if (input->type() != other->type()) {
    RETURN_STATUS_UNEXPECTED("Sub: tensor data type of input and other should be the same, but got: " +
                             input->type().ToString() + " and " + other->type().ToString());
  }
  Tensor::CreateEmpty(input->shape(), input->type(), output);
  auto type = input->type();
  std::string operation = "sub";
  if (type == DataType::DE_BOOL) {
    return BoolTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_INT8 || type == DataType::DE_INT16 || type == DataType::DE_INT32 ||
             type == DataType::DE_INT64) {
    return IntTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_UINT8 || type == DataType::DE_UINT16 || type == DataType::DE_UINT32 ||
             type == DataType::DE_UINT64) {
    return UintTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_FLOAT16 || type == DataType::DE_FLOAT32 || type == DataType::DE_FLOAT64) {
    return FloatTensorOperation(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED("Sub: tensor type not supported.");
  }
}

Status Mul(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
           std::shared_ptr<Tensor> *output) {
  // The two tensors should have same shape and type.
  if (input->shape() != other->shape()) {
    RETURN_STATUS_UNEXPECTED("Mul: tensor shape of input and other should be the same, but got: " +
                             input->shape().ToString() + " and " + other->shape().ToString());
  }

  if (input->type() != other->type()) {
    RETURN_STATUS_UNEXPECTED("Mul: tensor data type of input and other should be the same, but got: " +
                             input->type().ToString() + " and " + other->type().ToString());
  }
  Tensor::CreateEmpty(input->shape(), input->type(), output);
  auto type = input->type();
  std::string operation = "mul";
  if (type == DataType::DE_BOOL) {
    return BoolTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_INT8 || type == DataType::DE_INT16 || type == DataType::DE_INT32 ||
             type == DataType::DE_INT64) {
    return IntTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_UINT8 || type == DataType::DE_UINT16 || type == DataType::DE_UINT32 ||
             type == DataType::DE_UINT64) {
    return UintTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_FLOAT16 || type == DataType::DE_FLOAT32 || type == DataType::DE_FLOAT64) {
    return FloatTensorOperation(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED("Mul: tensor type not supported.");
  }
}

Status Div(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
           std::shared_ptr<Tensor> *output) {
  // The two tensors should have same shape and type.
  if (input->shape() != other->shape()) {
    RETURN_STATUS_UNEXPECTED("Div: tensor shape of input and other should be the same, but got: " +
                             input->shape().ToString() + " and " + other->shape().ToString());
  }
  if (input->type() != other->type()) {
    RETURN_STATUS_UNEXPECTED("Div: tensor data type of input and other should be the same, but got: " +
                             input->type().ToString() + " and " + other->type().ToString());
  }
  Tensor::CreateEmpty(input->shape(), input->type(), output);
  auto type = input->type();
  std::string operation = "div";
  if (type == DataType::DE_BOOL) {
    return BoolTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_INT8 || type == DataType::DE_INT16 || type == DataType::DE_INT32 ||
             type == DataType::DE_INT64) {
    return IntTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_UINT8 || type == DataType::DE_UINT16 || type == DataType::DE_UINT32 ||
             type == DataType::DE_UINT64) {
    return UintTensorOperation(input, other, output, operation);
  } else if (type == DataType::DE_FLOAT16 || type == DataType::DE_FLOAT32 || type == DataType::DE_FLOAT64) {
    return FloatTensorOperation(input, other, output, operation);
  } else {
    RETURN_STATUS_UNEXPECTED("Div: tensor type not supported.");
  }
}
}  // namespace dataset
}  // namespace mindspore
