/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_PARAMETER_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_PARAMETER_H

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/op_base.h"

//#define tile_num 8
#define TILE_NUM 8

struct Packed {
    bool packed_{};
    void *data_{};
    int n_dim_{};
    int *stride_{};
    int *shape_{};
    size_t data_size_{};
    // data type
    ~Packed() {
        if (data_ != nullptr) {
            free(data_);
            data_ = nullptr;
        }
        delete[] shape_;
        shape_ = nullptr;
        delete[] stride_;
        stride_ = nullptr;
    }
};


struct ConvParameter {
    OpParameter op_parameter;
    int kernel_h_{};
    int kernel_w_{};
    int stride_h_{};
    int stride_w_{};
    int dilation_h_{};
    int dilation_w_{};
    int pad_h_{};
    int pad_w_{};
    int pad_u_{};
    int pad_d_{};
    int pad_l_{};
    int pad_r_{};
    int group_{};
    int n_dim_{};
    char pad_mode_[100];
    int input_batch_{};
    int input_h_{};
    int input_w_{};
    int input_channel_{};
    int output_batch_{};
    int output_h_{};
    int output_w_{};
    int output_channel_{};
    float fp_out_act_min_{};
    float fp_out_act_max_{};
    QuantArg quant_arg_{};
    char act_type_[100];
    char fmk_type_[100];
    char format_[100];
    char quant_type_[100];
};


#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_PARAMETER_H
