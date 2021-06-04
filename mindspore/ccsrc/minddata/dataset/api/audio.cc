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

#include "minddata/dataset/include/dataset/audio.h"

#include "minddata/dataset/audio/ir/kernels/audio_ir.h"

namespace mindspore {
namespace dataset {

namespace audio {
    struct LowpassBiquad::Data {
  Data(int32_t sample_rate, float_t cutoff_freq, float_t Q)
            : sample_rate_(sample_rate),
              cutoff_freq_(cutoff_freq),
              Q_(Q) {}
        int32_t sample_rate_;
        float_t cutoff_freq_;
        float_t Q_;

};

LowpassBiquad::LowpassBiquad(int32_t sample_rate, float_t cutoff_freq, float_t Q)
    : data_(std::make_shared<Data>(sample_rate, cutoff_freq, Q)) {}

std::shared_ptr<TensorOperation> LowpassBiquad::Parse() {
    return std::make_shared<LowpassBiquadOperation>(data_->sample_rate_, data_->cutoff_freq_, data_->Q_);
}
}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
