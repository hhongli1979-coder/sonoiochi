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
#include "minddata/dataset/audio/kernels/lowpass_biquad_op.h"
#include "minddata/dataset/audio/kernels/data_utils.h"

namespace mindspore {
namespace dataset {

namespace audio {
// LowpassBiquadOperation
LowpassBiquadOperation::LowpassBiquadOperation(int32_t sample_rate, float_t cutoff_freq, float_t Q)
    : sample_rate_(sample_rate),
      cutoff_freq_(cutoff_freq),
      Q_(Q){}

Status LowpassBiquadOperation::ValidateParams() { 
  // Translate
  if (sample_rate_ <= 0) {
    std::string err_msg =
      "LowpassBiquad: sample rate expecting a postive value, got: sample_rate = " + std::to_string(sample_rate_);
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }
  // RETURN_IF_NOT_OK(ValidateScalar("Affine", "translate", translation_[0], {-1, 1}, false, false));
  // RETURN_IF_NOT_OK(ValidateScalar("Affine", "translate", translation_[1], {-1, 1}, false, false));
  
  // Shear
  if (cutoff_freq_ <= 0) {
    std::string err_msg = "LowpassBiquad: cutoff freq expecting a postive value, got: cutoff_freq = " + std::to_string(cutoff_freq_);
    MS_LOG(ERROR) << err_msg;
    RETURN_STATUS_SYNTAX_ERROR(err_msg);
  }

  return Status::OK();
}

std::shared_ptr<TensorOp> LowpassBiquadOperation::Build() {
  std::shared_ptr<LowpassBiquadOp> tensor_op = 
    std::make_shared<LowpassBiquadOp>(sample_rate_,cutoff_freq_,Q_);
  return tensor_op;
}

Status LowpassBiquadOperation::to_json(nlohmann::json *out_json) {
  nlohmann::json args;
  args["sample_rate"] = sample_rate_;
  args["cutoff_freq"] = cutoff_freq_;
  args["Q"] = Q_;
  *out_json = args;
  return Status::OK();
}
}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
