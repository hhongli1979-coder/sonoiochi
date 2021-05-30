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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_SPECTROGRAM_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_SPECTROGRAM_OP_H_

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/core/tensor_shape.h"
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mindspore {
namespace dataset {
class SpectrogramOp : public TensorOp {
 public:

    explicit SpectrogramOp(
                  int n_fft=400,
                  int win_length=0,
                  int hop_length=0,
                  int pad=0,
                  std::string window = "Hanning",
                  float power = 2.0,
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

    //算子的构造函数，入参跟控制参数功能的参数

    ~SpectrogramOp()  = default;

    Status Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) override;

    std::string Name() const override{ return kSpectrogramOp; };

    // （可选）声明函数 OutputShape，在算子会改变输出尺寸时需要重写
    Status OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) override;
    // （可选）声明函数 OutputType，在算子会改变输出数据类型时需要重写
    Status OutputType(const std::vector<DataType> &inputs, std::vector<DataType> &outputs) override;

 protected:  //这些参数有待研究，初步理解为内部参数
    int n_fft_;
    int win_length_;
    int hop_length_;
    int pad_;
    std::string window_;
    float power_;
    bool normalized_;
    std::map<std::string, int64_t> wkwargs_;
};

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_KERNELS_SPECTROGRAM_OP_H_
