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
#include "minddata/dataset/audio/kernels/spectrogram_op.h"

namespace mindspore {
namespace dataset {

namespace audio {
 // ExampleOperation 类的构造函数
    SpectrogramOperation::SpectrogramOperation(
                  int n_fft=400,
                  int win_length=0,
                  int hop_length=0,
                  int pad=0,
                  std::string window = "Hanning",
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
                      wkwargs_(wkwargs){}

    // SpectrogramOperation 的入参校验，注意对算子运算造成异常的参数进行校验
    Status SpectrogramOperation::ValidateParams(){
        // 对 Spectrogram 算子的入参做一些校验
        //···
        if(n_fft_ <= 0){
            std::string err_msg ="n_fft is invalidateParams,expected n_fft >= 0,";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
        }
        if(win_length_ < 0){
            std::string err_msg ="win_length_ is invalidateParams,expected win_length > 0,";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
        }
        if(hop_length_ < 0){
            std::string err_msg ="hop_length_ is invalidateParams,expected hop_length > 0,";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
        }
        if(pad_ < 0){
            std::string err_msg ="pad_ is invalidateParams,expected pad >= 0,";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
        }

        std::string window_types[] = {"hanning","Hanning","hamming","Hamming","Kaiser","kaiser","blackman","Blackman","bartlett","Bartlett"};
        if(window_ != ""){
            for(int i=0;i<10;i++){
                if(window_ == window_types[i])
                    return Status::OK();
            }
            std::string err_msg ="window_types should be in the five types :hanning,hamming,kaiser,blackman,bartlett";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
        }

        if(win_length_ > n_fft_){
            std::string err_msg ="expected win_length  < = n_fft !!!";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);}

        // 返回一个正常的状态码
        return Status::OK();
    }

     // 在此处构建一个 SpectrogramOp 并返回即可
    std::shared_ptr<TensorOp> SpectrogramOperation::Build() {
        std::shared_ptr<SpectrogramOp> tensor_op = std::make_shared<SpectrogramOp>(n_fft_,
                                                                                   win_length_,
                                                                                   hop_length_,
                                                                                   pad_,
                                                                                   window_,
                                                                                   power_,
                                                                                   normalized_,
                                                                                   wkwargs_);
        return tensor_op;
    }
}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
