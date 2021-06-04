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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_

#include <vector>
#include <cmath>
#include <memory>
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
  
/// \brief Compute Normalized Cross-Correlation Function (NCCF).
/// \param input: Tensor of shape <channel,waveform_length>
/// \param output: Tensor of shape <channel, num_of_frames, lags>
/// \param sample_rate: The sample rate of the waveform (Hz).
/// \param frame_time: Duration of a frame.
/// \param freq_low: Lowest frequency that can be detected (Hz).
/// \return Status code
template <typename T>
Status ComputeNccf(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, int32_t sample_rate,
                   float frame_time, int32_t freq_low) {
  std::shared_ptr<Tensor> out;
  auto channel = input->shape()[0];
  auto waveform_length = input->shape()[1];
  size_t x_idx = 0;
  size_t channel_idx = 1;

  int32_t lags = int32_t(ceil(float(sample_rate) / freq_low));
  int32_t frame_size = int32_t(ceil(sample_rate * frame_time));
  int32_t num_of_frames = int32_t(ceil(float(waveform_length) / frame_size));
  int32_t p = lags + num_of_frames * frame_size - waveform_length;
  TensorShape output_shape({channel, num_of_frames, lags});
  DataType intput_type = input->type();
  Tensor::CreateEmpty(output_shape, intput_type, &out);
  // pad p 0 in -1 dimension
  std::vector<T> signal;
  // Tensor -> vector
  for (auto itr = input->begin<T>(); itr != input->end<T>();) {
    while (x_idx < waveform_length * channel_idx) {
      signal.push_back(*itr);
      ++itr;
      ++x_idx;
    }
    // Each channel is processed with the sliding window
    // waveform：[channel, time] -->  waveform：[channel, time+p]
    for (size_t i = 0; i < p; ++i) {
      signal.push_back(0.0);
    }
    if (x_idx % waveform_length == 0) {
      ++channel_idx;
    }
  }
  // compute ncc
  for (dsize_t lag = 1; lag <= lags; ++lag) {
    // compute one ncc
    // one ncc out
    std::vector<T> out_vec;
    channel_idx = 1;
    x_idx = 0;
    size_t win_idx = 0;
    size_t waveform_length_p = waveform_length + p;
    // Traversal signal
    for (auto itr = signal.begin(); itr != signal.end();) {
      // Each channel is processed with the sliding window
      size_t s1 = x_idx;
      size_t s2 = x_idx + lag;
      size_t frame_count = 0;
      T s1_norm = 0;
      T s2_norm = 0;
      T ncc_umerator = 0;
      T ncc = 0;
      while (x_idx < waveform_length_p * channel_idx) {
        // Sliding window
        if (frame_count == num_of_frames) {
          ++itr;
          ++x_idx;
          continue;
        }
        if (win_idx < frame_size) {
          ncc_umerator += signal[s1] * signal[s2];
          s1_norm += signal[s1] * signal[s1];
          s2_norm += signal[s2] * signal[s2];
          ++win_idx;
          ++s1;
          ++s2;
        }
        if (win_idx == frame_size) {
          if (s1_norm != 0.0 && s2_norm != 0.0)
            ncc = ncc_umerator / s1_norm / s2_norm;
          else
            ncc = 0.0;
          out_vec.push_back(ncc);
          ncc_umerator = 0.0;
          s1_norm = 0.0;
          s2_norm = 0.0;
          ++frame_count;
          win_idx = 0;
        }
        ++itr;
        ++x_idx;
      }

      if (x_idx % waveform_length_p == 0) {
        ++channel_idx;
      }
    }  // compute one ncc
    // cat tensor
    auto itr_out = out_vec.begin();
    for (dsize_t s_0 = 0; s_0 < channel; ++s_0) {
      for (dsize_t s_1 = 0; s_1 < num_of_frames; ++s_1) {
        out->SetItemAt({s_0, s_1, lag - 1}, *itr_out);
        ++itr_out;
      }
    }
  }  // compute ncc
  *output = out;
  return Status::OK();
}

/// \brief For each frame, take the highest value of NCCF.
/// \param input: Tensor of shape <channel, num_of_frames, lags>
/// \param output: Tensor of shape <channel, num_of_frames>
/// \param sample_rate: The sample rate of the waveform (Hz).
/// \param freq_high: Highest frequency that can be detected (Hz).
/// \return Status code
template <typename T>
Status FindMaxPerFrame(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, int32_t sample_rate,
                       int32_t freq_high) {
  std::shared_ptr<Tensor> out;
  std::vector<T> signal;
  std::vector<int> out_vect;
  auto channel = input->shape()[0];
  auto num_of_frames = input->shape()[1];
  auto lags = input->shape()[2];
  int32_t lag_min = int32_t(ceil(float(sample_rate) / freq_high));
  TensorShape out_shape({channel, num_of_frames});
  for (auto itr = input->begin<T>(); itr != input->end<T>(); ++itr) {
    signal.push_back(*itr);
  }
  // find the best nccf
  auto best_max_value = 0.0;
  auto half_max_value = 0.0;
  int32_t best_max_indices = 0;
  int32_t half_max_indices = 0;
  float thresh = 0.99;
  auto lags_half = lags / 2;
  for (dsize_t s_0 = 0; s_0 < channel; ++s_0) {
    for (dsize_t s_1 = 0; s_1 < num_of_frames; ++s_1) {
      auto index_01 = s_0 * num_of_frames * lags + s_1 * lags + lag_min;
      best_max_value = signal[index_01];
      half_max_value = signal[index_01];
      best_max_indices = lag_min;
      half_max_indices = lag_min;
      for (dsize_t s_2 = 0; s_2 < lags; ++s_2) {
        if (s_2 > lag_min) {
          auto index_02 = s_0 * num_of_frames * lags + s_1 * lags + s_2;
          if (signal[index_02] > best_max_value) {
            best_max_value = signal[index_02];
            best_max_indices = s_2;
            if (s_2 < lags_half) {
              half_max_value = signal[index_02];
              half_max_indices = s_2;
            }
          }
        }
      }
      // Add back minimal lag
      // Add 1 empirical calibration offset
      if (half_max_value > best_max_value * thresh)
        out_vect.push_back(half_max_indices + 1);
      else
        out_vect.push_back(best_max_indices + 1);
    }
  }
  Tensor::CreateFromVector(out_vect, out_shape, &out);
  *output = out;
  return Status::OK();
}

/// \brief Apply median smoothing to the 1D tensor over the given window.
/// \param input: Tensor of shape<channel, num_of_frames>
/// \param output: Tensor of shape <channel, num_of_window>
/// \param win_length: The window length for median smoothing (in number of frames).
/// \return Status code
Status MedianSmoothing(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output, int32_t win_length);

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_DATA_UTILS_H_
