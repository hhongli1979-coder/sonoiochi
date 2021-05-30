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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_AUDIO_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_AUDIO_H_
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "include/api/dual_abi_helper.h"
#include "include/api/status.h"
#include "minddata/dataset/include/constants.h"
#include "minddata/dataset/include/transforms.h"



namespace mindspore {
namespace dataset {
class TensorOperation;
namespace audio {
// 添加 Spectrogram 的 API 接口类，其继承自 TensorTransform 基类，主要作用是通过 Parse 接口返回中间表示 ExampleOperation

/// \brief Spectrogram TensorTransform.
/// \notes what does example op do.
class Spectrogram : public TensorTransform {
public:
    /// \brief Constructor.
    /// \param[in] arg1 xxxxxxxxxxx.
    /// \param[in] arg2 xxxxxxxxxxxx.
    Spectrogram(int n_fft,
                int win_length,
                int hop_length,
                int pad,
                std::string window,
                float power,
                bool normalized,
                std::map<std::string, int64_t> wkwargs);

    /// \brief Destructor.
    ~Spectrogram()  = default;

    /// \brief Function to convert TensorTransform object into a TensorOperation object.
    /// \return Shared pointer to TensorOperation object.
    std::shared_ptr<TensorOperation> Parse() override;

protected:
    int n_fft_;
    int win_length_;
    int hop_length_;
    int pad_;
    std::string window_;
    float power_;
    bool normalized_;
    std::map<std::string, int64_t> wkwargs_;

};  // namespace audio
}  // namespace dataset
}  // namespace mindspore
}
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_AUDIO_H_
