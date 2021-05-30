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

#include "minddata/dataset/include/audio.h"
#include "minddata/dataset/include/transforms.h"
#include "minddata/dataset/audio/ir/kernels/audio_ir.h"


namespace mindspore {
namespace dataset {

namespace audio {
// SpectrogramOperation 类的构造函数
Spectrogram::Spectrogram(
                  int n_fft=400,
                  int win_length=0,
                  int hop_length=0,
                  int pad=0,
                  std::string window = "Hamming",
                  float power = 2.,
                  bool normalized = false,
                  std::map<std::string, int64_t> wkwargs = {{"none",1}}
                  ) : n_fft_(n_fft),
                      win_length_(win_length),
                      hop_length_(hop_length),
                      pad_(pad),
                      window_(window),
                      power_(power),
                      normalized_(normalized),
                      wkwargs_(wkwargs){};

std::shared_ptr<TensorOperation> Spectrogram::Parse() {
        return std::make_shared<SpectrogramOperation>(n_fft_,
                                                  win_length_,
                                                  hop_length_,
                                                  pad_,
                                                  window_,
                                                  power_,
                                                  normalized_,
                                                  wkwargs_);
}

}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
