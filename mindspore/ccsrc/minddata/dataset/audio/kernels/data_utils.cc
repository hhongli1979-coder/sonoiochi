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
#include "minddata/dataset/audio/kernels/data_utils.h"
namespace mindspore {
namespace dataset {
Status BiquadFloat32(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, double b0, double b1,
                     double b2, double a0, double a1, double a2, bool clamp) {
  IO_CHECK(input, output);
  //  pack batch
  TensorShape input_shape = input->shape();
  TensorShape toShape({input->Size() / input_shape[-1], input_shape[-1]});
  input->Reshape(toShape);
  auto shape_0 = input->shape()[0];
  auto shape_1 = input->shape()[1];
  std::vector<float> signal;
  std::shared_ptr<Tensor> out;
  std::vector<float> out_vect(shape_0 * shape_1);
  size_t x_idx = 0;
  size_t channel_idx = 1;
  size_t m_num_order = 2;
  size_t m_den_order = 2;
  // init  A_coeffs and B_coeffs by div(a0)
  a1 /= a0;
  a2 /= a0;
  b0 /= a0;
  b1 /= a0;
  b2 /= a0;
  // Sliding window
  float *m_px = new float[m_num_order + 1];
  float *m_py = new float[m_den_order + 1];

  // Tensor -> vector
  for (auto itr = input->begin<float>(); itr != input->end<float>();) {
    while (x_idx < shape_1 * channel_idx) {
      signal.push_back(*itr);
      itr++;
      x_idx++;
    }
    // Sliding window
    m_px[0] = 0;
    m_px[1] = 0;
    for (size_t j = 0; j <= m_den_order; j++) {
      m_py[j] = 0;
    }
    // Each channel is processed with the sliding window
    for (size_t i = x_idx - shape_1; i < x_idx; i++) {
      m_px[m_num_order] = signal[i];
      m_py[m_num_order] = m_py[m_num_order] + b0 * m_px[2] + b1 * m_px[1] + b2 * m_px[0];
      m_py[m_num_order] = m_py[m_num_order] - a1 * m_py[1] - a2 * m_py[0];
      if (clamp) {
        if (m_py[2] > 1.)
          out_vect[i] = 1.;
        else if (m_py[2] < -1.)
          out_vect[i] = -1.;
        else
          out_vect[i] = m_py[2];
      } else {
        out_vect[i] = m_py[2];
      }
      if (i + 1 == x_idx) continue;
      for (size_t j = 0; j < m_num_order; j++) {
        m_px[j] = m_px[j + 1];
      }
      for (size_t j = 0; j < m_num_order; j++) {
        m_py[j] = m_py[j + 1];
      }
      m_py[m_num_order] = 0;
    }
    if (x_idx % shape_1 == 0) {
      ++channel_idx;
    }
  }
  // unpack batch
  Tensor::CreateFromVector(out_vect, input_shape, &out);
  *output = out;
  return Status::OK();
}
Status BiquadFloat64(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, double b0, double b1,
                     double b2, double a0, double a1, double a2, bool clamp) {
  IO_CHECK(input, output);
  //  pack batch
  TensorShape input_shape = input->shape();
  TensorShape toShape({input->Size() / input_shape[-1], input_shape[-1]});
  input->Reshape(toShape);
  auto shape_0 = input->shape()[0];
  auto shape_1 = input->shape()[1];
  std::vector<double> signal;
  std::shared_ptr<Tensor> out;
  std::vector<double> out_vect(shape_0 * shape_1);
  size_t x_idx = 0;
  size_t channel_idx = 1;
  size_t m_num_order = 2;
  size_t m_den_order = 2;
  // init  A_coeffs and B_coeffs by div(a0)
  a1 /= a0;
  a2 /= a0;
  b0 /= a0;
  b1 /= a0;
  b2 /= a0;
  // Sliding window
  double *m_px = new double[m_num_order + 1];
  double *m_py = new double[m_den_order + 1];

  // Tensor -> vector
  for (auto itr = input->begin<double>(); itr != input->end<double>();) {
    while (x_idx < shape_1 * channel_idx) {
      signal.push_back(*itr);
      itr++;
      x_idx++;
    }
    // Sliding window
    m_px[0] = 0;
    m_px[1] = 0;
    for (size_t j = 0; j <= m_den_order; j++) {
      m_py[j] = 0;
    }
    // Each channel is processed with the sliding window
    for (size_t i = x_idx - shape_1; i < x_idx; i++) {
      m_px[m_num_order] = signal[i];
      m_py[m_num_order] = m_py[m_num_order] + b0 * m_px[2] + b1 * m_px[1] + b2 * m_px[0];
      m_py[m_num_order] = m_py[m_num_order] - a1 * m_py[1] - a2 * m_py[0];
      if (clamp) {
        if (m_py[2] > 1.)
          out_vect[i] = 1.;
        else if (m_py[2] < -1.)
          out_vect[i] = -1.;
        else
          out_vect[i] = m_py[2];
      } else {
        out_vect[i] = m_py[2];
      }

      if (i + 1 == x_idx) continue;
      for (size_t j = 0; j < m_num_order; j++) {
        m_px[j] = m_px[j + 1];
      }
      for (size_t j = 0; j < m_num_order; j++) {
        m_py[j] = m_py[j + 1];
      }
      m_py[m_num_order] = 0;
    }
    if (x_idx % shape_1 == 0) {
      ++channel_idx;
    }
  }
  // unpack batch
  Tensor::CreateFromVector(out_vect, input_shape, &out);
  *output = out;
  return Status::OK();
}

Status BiquadFloat16(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, double b0, double b1,
                     double b2, double a0, double a1, double a2, bool clamp) {
  IO_CHECK(input, output);
  //  pack batch
  TensorShape input_shape = input->shape();
  TensorShape toShape({input->Size() / input_shape[-1], input_shape[-1]});
  input->Reshape(toShape);
  auto shape_0 = input->shape()[0];
  auto shape_1 = input->shape()[1];
  std::vector<float16> signal;
  std::shared_ptr<Tensor> out;
  std::vector<float16> out_vect(shape_0 * shape_1);
  size_t x_idx = 0;
  size_t channel_idx = 1;
  size_t m_num_order = 2;
  size_t m_den_order = 2;
  // init  A_coeffs and B_coeffs by div(a0)
  a1 /= a0;
  a2 /= a0;
  b0 /= a0;
  b1 /= a0;
  b2 /= a0;
  // Sliding window
  float16 *m_px = new float16[m_num_order + 1];
  float16 *m_py = new float16[m_den_order + 1];

  // Tensor -> vector
  for (auto itr = input->begin<float16>(); itr != input->end<float16>();) {
    while (x_idx < shape_1 * channel_idx) {
      signal.push_back(*itr);
      itr++;
      x_idx++;
    }
    // Sliding window
    m_px[0] = float16(0);
    m_px[1] = float16(0);
    for (size_t j = 0; j <= m_den_order; j++) {
      m_py[j] = float16(0);
    }
    // Each channel is processed with the sliding window
    for (size_t i = x_idx - shape_1; i < x_idx; i++) {
      m_px[m_num_order] = signal[i];
      m_py[m_num_order] = m_py[m_num_order] + float16(b0) * m_px[2] + float16(b1) * m_px[1] + float16(b2) * m_px[0];
      m_py[m_num_order] = m_py[m_num_order] - float16(a1) * m_py[1] - float16(a2) * m_py[0];
      if (clamp) {
        if (m_py[2] > float16(1.))
          out_vect[i] = float16(1.);
        else if (m_py[2] < float16(-1.))
          out_vect[i] = float16(-1.);
        else
          out_vect[i] = m_py[2];
      } else {
        out_vect[i] = m_py[2];
      }

      if (i + 1 == x_idx) continue;
      for (size_t j = 0; j < m_num_order; j++) {
        m_px[j] = m_px[j + 1];
      }
      for (size_t j = 0; j < m_num_order; j++) {
        m_py[j] = m_py[j + 1];
      }
      m_py[m_num_order] = float16(0);
    }
    if (x_idx % shape_1 == 0) {
      ++channel_idx;
    }
  }
  // unpack batch
  Tensor::CreateFromVector(out_vect, input_shape, &out);
  *output = out;
  return Status::OK();
}
Status Biquad(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, double b0, double b1, double b2,
              double a0, double a1, double a2, bool clamp) {
  IO_CHECK(input, output);
  DataType input_type = input->type();
  if (input_type == DataType(DataType::DE_FLOAT64)) {
    return BiquadFloat64(input, output, b0, b1, b2, a0, a1, a2, clamp);
  } else if (input_type == DataType(DataType::DE_FLOAT32)) {
    return BiquadFloat32(input, output, b0, b1, b2, a0, a1, a2, clamp);
  } else {
    return BiquadFloat16(input, output, b0, b1, b2, a0, a1, a2, clamp);
  }
}
}  // namespace dataset
}  // namespace mindspore
