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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_AUDIO_DATA_UTILS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_AUDIO_DATA_UTILS_H_

#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <complex>
// #include <opencv2/core.hpp>
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/include/dataset/constants.h"
#include "minddata/dataset/core/data_type.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/cv_tensor.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/core/tensor_row.h"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
namespace mindspore {
namespace dataset {

///
///@brief Compute delta coefficients of a tensor, usually a spectrogram:.. math::
/// d_t = \frac{\sum_{n=1}^{\text{N}} n (c_{t+n} - c_{t-n})}{2 \sum_{n=1}^{\text{N}} n^2}
/// where :math:`d_t` is the deltas at time :math:`t`,
/// :math:`c_t` is the spectrogram coeffcients at time :math:`t`,
/// :math:`N` is ``(win_length-1)//2``.
///
///@param specgram   specgram (Tensor): Tensor of audio of dimension [batch,n_freq,n_frame]
///@param out  Tensor: Tensor of deltas of dimension [batch,n_freq,n_frame]
///@param win_length win_length (int, optional): The window length used for computing delta (Default: ``5``)
///@param mode mode (str, optional): Mode parameter passed to padding (Default: ``"replicate"``)
///@return Status
///
Status ComputeDeltas(const TensorPtr specgram, TensorPtr *out, int32_t win_length, const BorderType &mode);

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_AUDIO_DATA_UTILS_H_