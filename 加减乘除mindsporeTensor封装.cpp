#include "mindspore/core/utils/shape_utils.h"
#include "mindspore/core/tensor.h"

using mindspore::ShapeVector;
using mindspore::Tensor;

class MyTensor : public Tensor {
 public:
  explicit MyTensor(const ShapeVector &shape, const mindspore::DataType &data_type)
      : Tensor(data_type, shape, nullptr) {}

  Tensor operator+(const Tensor &rhs) {
    if (this->shape() != rhs.shape() || this->data_type() != rhs.data_type()) {
      MS_LOG(ERROR) << "The shape or data type of the two tensors do not match.";
      return *this;
    }

    auto output = std::make_shared<MyTensor>(this->shape(), this->data_type());
    auto output_data = output->mutable_data();

    auto input_data_1 = static_cast<float *>(this->data_c());
    auto input_data_2 = static_cast<float *>(rhs.data_c());

    for (size_t i = 0; i < this->ElementsNum(); ++i) {
      output_data[i] = input_data_1[i] + input_data_2[i];
    }

    return *output;
  }

  Tensor operator-(const Tensor &rhs) {
    if (this->shape() != rhs.shape() || this->data_type() != rhs.data_type()) {
      MS_LOG(ERROR) << "The shape or data type of the two tensors do not match.";
      return *this;
    }

    auto output = std::make_shared<MyTensor>(this->shape(), this->data_type());
    auto output_data = output->mutable_data();

    auto input_data_1 = static_cast<float *>(this->data_c());
    auto input_data_2 = static_cast<float *>(rhs.data_c());

    for (size_t i = 0; i < this->ElementsNum(); ++i) {
      output_data[i] = input_data_1[i] - input_data_2[i];
    }

    return *output;
  }

  Tensor operator*(const Tensor &rhs) {
    if (this->shape() != rhs.shape() || this->data_type() != rhs.data_type()) {
      MS_LOG(ERROR) << "The shape or data type of the two tensors do not match.";
      return *this;
    }

    auto output = std::make_shared<MyTensor>(this->shape(), this->data_type());
    auto output_data = output->mutable_data();

    auto input_data_1 = static_cast<float *>(this->data_c());
    auto input_data_2 = static_cast<float *>(rhs.data_c());

    for (size_t i = 0; i < this->ElementsNum(); ++i) {
      output_data[i] = input_data_1[i] * input_data_2[i];
    }

    return *output;
  }

  Tensor MyTensor::operator/(const Tensor &rhs) {
    if (this->shape() != rhs.shape() || this->data_type() != rhs.data_type()) {
      MS_LOG(ERROR) << "The shape or data type of the two tensors do not match.";
      return *this;
    }

    auto output = std::make_shared<MyTensor>(this->shape(), this->data_type());
    auto output_data = output->mutable_data();

    auto input_data_1 = static_cast<float *>(this->data_c());
    auto input_data_2 = static_cast<float *>(rhs.data_c());

    for (size_t i = 0; i < this->ElementsNum(); ++i) {
      output_data[i] = input_data_1[i] / input_data_2[i];
    }

    return *output;
  }
