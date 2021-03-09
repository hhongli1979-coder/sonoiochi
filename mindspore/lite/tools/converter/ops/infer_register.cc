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
#include "src/runtime/infer_manager.h"
#include "schema/model_generated.h"
#include "nnacl/infer/audio_spectrogram_infer.h"
#include "nnacl/infer/fft_imag_infer.h"
#include "nnacl/infer/fft_real_infer.h"
#include "nnacl/infer/mfcc_infer.h"
#include "nnacl/infer/rfft_infer.h"
#include "nnacl/infer/while_infer.h"
#include "nnacl/infer/partial_infer.h"
#include "nnacl/infer/lin_space_infer.h"
#include "nnacl/infer/uniform_real_infer.h"

namespace mindspore {
namespace lite {
REG_INFER_SHAPE(fft_real, mindspore::schema::PrimitiveType_FftReal, FftRealInferShape)
REG_INFER_SHAPE(lin_space, mindspore::schema::PrimitiveType_LinSpace, LinSpaceInferShape)
REG_INFER_SHAPE(audio_spectrogram, mindspore::schema::PrimitiveType_AudioSpectrogram, AudioSpectrogramInferShape)
REG_INFER_SHAPE(fftimag, mindspore::schema::PrimitiveType_FftImag, FftImagInferShape)
REG_INFER_SHAPE(mfcc, mindspore::schema::PrimitiveType_Mfcc, MfccInferShape)
REG_INFER_SHAPE(partial, mindspore::schema::PrimitiveType_PartialFusion, PartialInferShape)
REG_INFER_SHAPE(rfft, mindspore::schema::PrimitiveType_Rfft, RfftInferShape)
REG_INFER_SHAPE(uniform_real, mindspore::schema::PrimitiveType_UniformReal, UniformRealInferShape)
REG_INFER_SHAPE(while_op, mindspore::schema::PrimitiveType_While, WhileInferShape)
}  // namespace lite
}  // namespace mindspore
