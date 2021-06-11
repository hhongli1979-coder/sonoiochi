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

#include "minddata/dataset/audio/ir/kernels/audio_ir.h"

#include "minddata/dataset/include/dataset/audio.h"

namespace mindspore {
namespace dataset {

namespace audio {
Status CreateDct(MSTensor *output, int n_mfcc, int n_mels, std::string norm) {
  RETURN_IF_NOT_OK(ValidateIntScalarPositive("CreateDct", "n_mfcc", n_mfcc));
  RETURN_IF_NOT_OK(ValidateFloatScalarPositive("CreateDct", "n_mels", n_mels));
  if (norm != "None" && norm != "ortho") {
    RETURN_IF_NOT_OK(StatusCode::kMDUnexpectedError);
  }
  std::shared_ptr<Tensor> dct;
  CreateDctOp(&dct, n_mfcc, n_mels, norm);
  *output = MSTensor(std::make_shared<mindspore::dataset::DETensor>(dct));
  return Status::OK();
};
}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
