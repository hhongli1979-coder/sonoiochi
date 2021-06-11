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
#include <cmath>
#include <memory>
#include <string>
#include <vector>
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/util/status.h"

const double PI = 3.141592653589793;
namespace mindspore {
namespace dataset {
/// \brief Create a DCT transformation matrix with shape (``n_mels``, ``n_mfcc``), normalized depending on norm.
/// \param n_mfcc (int): Number of mfc coefficients to retain.
/// \param n_mels (int): Number of mel filterbanks.
/// \param norm (str or None): Norm to use (either 'ortho' or None).
/// \return Tensor: The transformation matrix, to be right-multiplied to row-wise data of size (``n_mels``, ``n_mfcc``).
Status CreateDctOp(std::shared_ptr<Tensor> *output, int n_mfcc, int n_mels, std::string norm);

}  // namespace dataset
}  // namespace mindspore
#endif