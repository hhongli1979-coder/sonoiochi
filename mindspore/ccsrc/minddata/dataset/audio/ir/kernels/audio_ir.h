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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_IR_KERNELS_AUDIO_IR_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_IR_KERNELS_AUDIO_IR_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"

#include "minddata/dataset/audio/kernels/spectrogram_op.h"

#include "include/api/status.h"
#include "minddata/dataset/include/constants.h"
#include "minddata/dataset/include/transforms.h"
#include "minddata/dataset/kernels/ir/tensor_operation.h"
namespace mindspore {
namespace dataset {

namespace audio {

constexpr char kSpectrogramOperation[] = "Spectrogram";

// SpectrogramOperation 的定义
class SpectrogramOperation : public TensorOperation {
public:
    explicit SpectrogramOperation(
                  int n_fft,
                  int win_length,
                  int hop_length,
                  int pad,
                  std::string window,
                  float power,
                  bool normalized,
                  std::map<std::string,int64_t> wkwargs);

    ~SpectrogramOperation() = default;

    // （必选）通过重载 Build 函数，返回真正的 TensorOp -> ExampleOp
    std::shared_ptr<TensorOp> Build() override;

    // （必选）参数校验函数
    Status ValidateParams() override;

    // （必选）中间表示类的名称
    std::string Name() const override { return kSpectrogramOperation; }
private:
    int n_fft_;
    int win_length_;
    int hop_length_;
    int pad_;
    std::string window_;
    float power_;
    bool normalized_;
    std::map<std::string, int64_t> wkwargs_;
    };// class SpectrogramOperation
}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_IR_KERNELS_AUDIO_IR_H_
