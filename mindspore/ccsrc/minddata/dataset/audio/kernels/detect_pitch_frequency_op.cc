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

#include "minddata/dataset/audio/kernels/detect_pitch_frequency_op.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {

Status DetectPitchFrequencyOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  // check input type, it should be DE_FLOAT32  or DE_FLOAT64
  CHECK_FAIL_RETURN_UNEXPECTED(
    input->type() == DataType(DataType::DE_FLOAT32) || input->type() == DataType(DataType::DE_FLOAT64),
    "DetectPitchFrequency: input type should be float, but got " + input->type().ToString());
  std::shared_ptr<Tensor> nccf;
  std::shared_ptr<Tensor> indices;
  std::shared_ptr<Tensor> indices_ms;
  std::shared_ptr<Tensor> out;
  //  pack batch
  TensorShape input_shape = input->shape();
  TensorShape toShape({input->Size() / input_shape[-1], input_shape[-1]});
  input->Reshape(toShape);
  if (input->type() == DataType(DataType::DE_FLOAT32)) {
    ComputeNccf<float>(input, &nccf, sample_rate_, frame_time_, freq_low_);
    FindMaxPerFrame<float>(nccf, &indices, sample_rate_, freq_high_);
  } else {
    ComputeNccf<double>(input, &nccf, sample_rate_, frame_time_, freq_low_);
    FindMaxPerFrame<double>(nccf, &indices, sample_rate_, freq_high_);
  }
  MedianSmoothing(indices, &indices_ms, win_length_);

  // Convert indices to frequency
  double EPSILON = 1e-9;
  TensorShape freq_shape = indices_ms->shape();
  std::vector<float> out_vec;
  for (auto itr_fre = indices_ms->begin<int>(); itr_fre != indices_ms->end<int>(); ++itr_fre) {
    out_vec.push_back(sample_rate_ / (EPSILON + *itr_fre));
  }

  // unpack batch
  std::vector<dsize_t> out_shape_vec = input_shape.AsVector();
  out_shape_vec[out_shape_vec.size() - 1] = freq_shape[-1];
  TensorShape out_shape(out_shape_vec);
  Tensor::CreateFromVector(out_vec, out_shape, &out);
  *output = out;
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
