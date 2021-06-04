/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

// 引入声明算子类的头文件
#include "minddata/dataset/audio/kernels/lowpass_biquad_op.h"
#include "minddata/dataset/audio/kernels/data_utils.h"

#define PI acos(-1)
// 定义命名空间mindspore::dataset
namespace mindspore {
namespace dataset {
// 实现算子类的Compute 函数

const float_t LowpassBiquadOp::kQ = 0.707;
//constructor
LowpassBiquadOp::LowpassBiquadOp(int32_t sample_rate, float_t cutoff_freq,
                                float_t Q)
        : sample_rate_(sample_rate),
          cutoff_freq_(cutoff_freq),
          Q_(Q){}

          
Status LowpassBiquadOp::Compute(const std::shared_ptr<Tensor> &input,
std::shared_ptr<Tensor> *output)
{
    IO_CHECK(input, output);
    float_t w0, alpha, b0, b1, b2, a0, a1, a2;
    w0 = 2 * PI * cutoff_freq_ / sample_rate_;
    alpha = sin(w0) / 2 / Q_;

    b0 = (1 - cos(w0)) / 2;
    b1 = 1 - cos(w0);
    b2 = b0;
    a0 = 1 + alpha;
    a1 = -2 * cos(w0);
    a2 = 1 - alpha;
    RETURN_IF_NOT_OK(Biquad(input,output, b0, b1, b2, a0, a1, a2));
    return Status::OK();
}
} // namespace dataset
} // namespace mindspore
