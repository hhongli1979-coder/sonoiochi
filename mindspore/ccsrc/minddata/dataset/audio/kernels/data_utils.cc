/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_shape.h"

#include <algorithm>
#include <vector>

namespace mindspore {
namespace dataset {
Status Biquad(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, 
              float_t b0, float_t b1, float_t b2, float_t a0, float_t a1, float_t a2) {
  std::vector<float_t> v_a = {a0, a1, a2};
  std::vector<float_t> v_b = {b0, b1, b2};
  std::shared_ptr<Tensor> tensor_a;
  Tensor::CreateFromVector(v_a, &tensor_a);
  std::shared_ptr<Tensor> tensor_b;
  Tensor::CreateFromVector(v_b, &tensor_b);
  RETURN_IF_NOT_OK(Lfilter(input, output, tensor_a, tensor_b));

  return Status::OK();
}
Status Lfilter(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, 
               const std::shared_ptr<Tensor> &a_coeffs, const std::shared_ptr<Tensor> &b_coeffs,
               bool clamp) {
  TensorShape shape = input->shape();
  // shape_r1 is the last dimension of waveform.shape
  std::vector<int64_t> s_V = shape.AsVector();
  int32_t shape_r0 = 1;
  int32_t shape_r1 = s_V[s_V.size()-1];
  for(int32_t i=0; i<s_V.size()-1; i++){
      shape_r0 *= s_V[i];
  }
  // 这里和tensor_shape.h中用法不一样，但是这样不报错
  TensorShape shape_r{shape_r0,shape_r1};
  std::shared_ptr<Tensor> input_reshape;
  Tensor::CreateFromTensor(input, &input_reshape);
  input_reshape->Reshape(shape_r);

  if (a_coeffs->shape().AsVector()[0] !=b_coeffs->shape().AsVector()[0]){
      RETURN_STATUS_UNEXPECTED("Unmatched Shape: a_coeffs and b_coeffs!");
  }
  // assert len(waveform.size()) == 2
  if (input_reshape->shape().AsVector().size() != 2){
      RETURN_STATUS_UNEXPECTED("Waveform has a wrong shape!");
  }

  std::vector< std::vector<float_t> > waveform(shape_r0, std::vector<float_t> (shape_r1));
  for (int32_t i=0; i<shape_r0; i++) {
      for (int32_t j=0; j<shape_r1; j++) {
          float_t o;
          input_reshape->GetItemAt<float_t>(&o, {i, j});
          waveform[i][j] = o;
      }
  }
 
  std::vector<float_t> a_coe(a_coeffs->shape().AsVector()[0]);
  for(int32_t i=0; i<a_coeffs->shape().AsVector()[0];i++){
      float_t o;
      a_coeffs->GetItemAt<float_t>(&o, {i});
      a_coe[i]=o;
  }

  std::vector<float_t> b_coe(b_coeffs->shape().AsVector()[0]);
  for(int32_t i=0; i<b_coeffs->shape().AsVector()[0];i++){
      float_t o;
      b_coeffs->GetItemAt<float_t>(&o, {i});
      b_coe[i]=o;
  }

    int32_t n_channel = waveform.size();
    int32_t n_sample = waveform[0].size();
    int32_t n_order = a_coe.size();
    int32_t n_sample_padded = n_sample + n_order - 1;
    
    std::vector<std::vector<float_t> > padded_waveform(n_channel, std::vector<float_t>(n_sample_padded));
    for (int32_t i = 0; i < n_channel; i++)
    {
        std::vector<float_t> v1(n_order-1);      //大小为order 每个元素初始化为0
        std::vector<float_t> v2 = waveform[i]; //大小为 sample
        v1.insert(v1.end(), v2.begin(), v2.end());
        padded_waveform[i] = v1;
    }

    std::vector<std::vector<float_t> > padded_output_vec_waveform(n_channel, std::vector<float_t>(n_sample_padded)); //默认元素赋值0？

    std::vector<float_t> a_coe_flipped(a_coe);
    std::vector<float_t> b_coe_flipped(b_coe);
    reverse(a_coe_flipped.begin(), a_coe_flipped.end());
    reverse(b_coe_flipped.begin(), b_coe_flipped.end());
    
    std::vector<std::vector<std::vector<int32_t> > > window_idxs(n_channel, std::vector<std::vector<int32_t> >(n_order, std::vector<int32_t>(n_sample)));
    for (int32_t i = 0; i < n_channel; i++)
    {
        for (int32_t j = 0; j < n_order; j++)
        {
            for (int32_t k = 0; k < n_sample; k++)
            {
                window_idxs[i][j][k]=i*(n_order+n_sample-1)+j+k;
            }
        }
    }


    std::vector<std::vector<std::vector<float_t> > > take_vec(n_channel, std::vector<std::vector<float_t> >(n_order, std::vector<float_t>(n_sample)));
    for (int32_t i = 0; i < n_channel; i++)
    {
        for (int32_t j = 0; j < n_order; j++)
        {
            for (int32_t k = 0; k < n_sample; k++)
            {
                int32_t ele=window_idxs[i][j][k];
                int32_t row=(int32_t)ele/n_sample_padded;
                int32_t col=(int32_t)ele%n_sample_padded;
                take_vec[i][j][k]=padded_waveform[row][col];
            }
        }
    }

 std::vector<std::vector<float_t> > input_signal_windows(n_channel, std::vector<float_t>(n_sample));
  for (int32_t i=0; i<n_channel; i++){
      for (int32_t j=0; j<n_sample; j++){
          float_t elem_new = 0;
          for (int32_t k=0; k<n_order; k++){
               elem_new +=(take_vec[i][k][j]*b_coe_flipped[k]/a_coe[0]);
          }
          input_signal_windows[i][j]=elem_new;
      }
  }


  for(int32_t i=0;i<a_coe_flipped.size();i++){
      a_coe_flipped[i]/=a_coe[0];
  }

  std::vector<std::vector<float_t> > windowed_output_vec_signal(n_channel, std::vector<float_t>(n_order)); 
  std::vector<float_t> o0(n_channel);
  std::vector<float_t> at_result(n_channel);
  std::vector<float_t> addmv_result(n_channel);
    for (int32_t i=0; i<n_sample; i++){
      for (int32_t j=0; j<n_channel; j++){
          for (int32_t  k=0; k<n_order; k++){
            windowed_output_vec_signal[j][k]=padded_output_vec_waveform[j][i+k];
          }
          float_t elem_new = 0;
          for (int32_t k=0; k<n_order; k++){
             elem_new +=(a_coe_flipped[k]*windowed_output_vec_signal[j][k]);
          }
          padded_output_vec_waveform[j][i+n_order-1]=input_signal_windows[j][i]-elem_new;
      }
  }
  std::vector <std::vector <float_t> > output_vec(input_signal_windows);
  for (int32_t i=0; i<n_channel; i++){
      for (int32_t j=0; j<n_sample; j++){
          output_vec[i][j]=padded_output_vec_waveform[i][j+n_order-1];
      }
  }

  if (clamp == true) {
      for (int32_t i=0; i<n_channel; i++) {
          for (int32_t j=0; j<n_sample; j++) {
              output_vec[i][j] = std::min(std::max(output_vec[i][j], (float_t)-1), (float_t)1);
          }
      }
  }
  std::shared_ptr<Tensor> output_tensor;
  Tensor::CreateEmpty(shape_r, DataType(DataType::DE_FLOAT32), &output_tensor);
  for(int32_t i=0; i<shape_r0; i++){
      for(int32_t j=0; j<shape_r1; j++){
         output_tensor->SetItemAt({i, j}, output_vec[i][j]);
      }
  }


//   Tensor::CreateFromVector(output_vec, &output_tensor);
  output_tensor->Reshape(shape);

  *output = output_tensor;
  return Status::OK();

}

}  // namespace dataset
}  // namespace mindspore
