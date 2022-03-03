/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_INCLUDE_API_CFG_H
#define MINDSPORE_INCLUDE_API_CFG_H

#include <cstddef>
#include <string>
#include <vector>
#include <memory>
#include "include/api/data_type.h"
#include "include/api/dual_abi_helper.h"
#include "include/api/types.h"

namespace mindspore {

class MixPrecisionCfg {
 public:
  MixPrecisionCfg() {
    this->dynamic_loss_scale_ = false;
    this->loss_scale_ = 128.0f;
    this->num_of_not_nan_iter_th_ = 1000;
  }

  ~MixPrecisionCfg() = default;

  bool dynamic_loss_scale_ = false;   /**< Enable\disable dynamic loss scale during mix precision training */
  float loss_scale_;                  /**< Initial loss scale factor  */
  uint32_t num_of_not_nan_iter_th_;   /**< a threshold for modifying loss scale when dynamic loss scale is enabled */
  bool is_raw_mix_precision_ = false; /**< Is mix precision model export from mindspore  */
};

class TrainCfg {
 public:
  TrainCfg() { this->loss_name_ = "_loss_fn"; }

  ~TrainCfg() = default;

  OptimizationLevel optimization_level_ = kO0;
  std::string loss_name_;             /**< Set part of the name that identify a loss kernel */
  MixPrecisionCfg mix_precision_cfg_; /**< Mix precision configuration */
  bool accumulate_gradients_ = false;
};

class ConvConfig {
 public:
  ConvConfig() = default;
  int in_channel_ = 3;                          /**< The channel number of the input of the Conv2d layer */
  int out_channel_ = 3;                         /**< The channel number of the output tensor of the Conv2d layer */
  std::vector<int64_t> kernel_size_ = {3, 3};   /**< Specifies the height and width of the 2D convolution kernel. */
  std::vector<int64_t> stride_ = {1, 1};        /**< The movement stride of the 2D convolution kernel */
  std::vector<int64_t> padding_ = {0, 0, 0, 0}; /**< The top, bottom, left, and right padding input */
  std::vector<int64_t> dilation_ = {1, 1};      /**< diletion height and width*/
  int group_ = 1;                               /**< Splits filter into groups, `in_channels` and `out_channels` must be
                                          divisible by `group`. If the group is equal to `in_channels` and `out_channels`,
                                          this 2D convolution layer also can be called 2D depthwise convolution layer */
  bool has_bias = false;                        /** < Whether the Conv2d layer has a bias parameter */
  std::string weight_init_ =
    "normal"; /**< Initialization method of weight parameter ("normal","uniform", "ones", "zeros") */
  std::string pad_mode_ = "same"; /**<  Specifies padding mode. The optional values are "same", "valid", "pad" */

 private:
  std::string bias_init_ = "zeros";
  std::string data_format;
  bool transposed = false;
};

class AdamConfig {
 public:
  float learning_rate_ = 1e-3;
  float beta1_ = 0.9;
  float beta2_ = 0.999;
  float eps_ = 1e-08;
  bool use_nesterov_ = false;

 private:
  float weight_decay_ = 0.f;
  float loss_scale_ = 1;
};

class SoftMaxCrossEntropyCfg {
 public:
  std::string reduction = "mean"; /**<  Specifies reduction mode. The optional values are "none", "mean", "sum" */
 private:
  bool sparse_ = false;
};

class DenseConfig {
 public:
  int in_channels_; /**< The number of channels in the input space */
  int out_channels_; /**< The number of channels in the output space */
  bool has_bias_ = false; /** Specifies whether the layer uses a bias vector **/
 private:
  std::string weight_init_ = "normal";
  std::string bias_init_ = "zeros";
  std::string activation_ = "none";
};

class PoolingConfig {
 public:
  PoolingConfig() = default;
  std::vector<int64_t> kernel_size_ = {1, 1};   /**< Specifies the height and width of the 2D kernel. */
  std::vector<int64_t> stride_ = {1, 1};        /**< The movement stride of the 2D kernel */
  std::string pad_mode_ = "same";               /**<  Specifies padding mode. The optional values are "same", "valid" */
};

}  // namespace mindspore
#endif  // MINDSPORE_INCLUDE_API_CFG_H
