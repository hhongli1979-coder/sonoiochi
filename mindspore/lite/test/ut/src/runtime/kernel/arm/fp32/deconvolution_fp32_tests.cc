/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <memory>
#include "src/common/log_adapter.h"
#include "common/common_test.h"
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/fp32/deconvolution_fp32.h"
#include "mindspore/lite/nnacl/fp32/deconv_fp32.h"
#include "mindspore/lite/nnacl/op_base.h"

namespace mindspore {
class TestDeConvolutionFp32 : public mindspore::CommonTest {
 public:
  TestDeConvolutionFp32() = default;
};

int DeConvTestInit2(std::vector<lite::Tensor *> *inputs_, std::vector<lite::Tensor *> *outputs_,
                    ConvParameter *conv_param, float **correct) {
  auto *in_t = new lite::Tensor(kNumberTypeFloat, {1, 4, 2, 3}, schema::Format_NHWC, lite::Tensor::Category::VAR);
  in_t->MallocData();
  float in[] = {7.7566547,   19.250782, 17.923292,   13.584222, 3.3293908,  9.734102,   18.83455,  -1.5142503,
                -0.29382008, 18.686155, 0.087307654, 4.2010098, -2.2539594, 4.1795673,  13.142356, -3.5939367,
                16.505789,   19.899279, 8.556229,    19.969376, -6.2355065, -2.3804698, -9.027744, 9.5542}; /* nhwc */
  memcpy(in_t->MutableData(), in, sizeof(float) * in_t->ElementsNum());
  inputs_->push_back(in_t);

  auto *weight_t =
    new lite::Tensor(kNumberTypeFloat, {3, 3, 3, 2}, schema::Format_NHWC, lite::Tensor::Category::CONST_TENSOR);
  weight_t->MallocData();
  float weight[] = {-0.39557076, 0.15087655,  0.35216075,  -0.20893791, 0.28683448,  0.08006268,  0.9830812,
                    0.27212173,  0.5171944,   -0.0014505,  0.78694165,  0.25425306,  0.16605458,  -0.06127124,
                    0.07637237,  -0.5596424,  -0.26599348, 0.223331,    -0.45220536, -0.17021523, 0.20895825,
                    -0.07697097, 0.17581257,  0.09553282,  0.5369023,   -0.6631143,  0.51170826,  -0.5332868,
                    -0.19414032, -0.7109704,  -0.05779554, -0.05178713, 0.3592201,   -0.05532698, 0.06928781,
                    -0.5730523,  -0.21037689, -0.01435696, 0.33056936,  0.51348346,  -0.28136733, -0.36971128,
                    -0.10048455, 0.09297352,  -0.27097073, -0.08646037, -0.06631696, -0.1684566,  0.31797925,
                    -0.06270258, 0.00119315,  -0.2821196,  -0.5166795,  -0.09961014}; /* nhwc */
  memcpy(weight_t->MutableData(), weight, sizeof(float) * weight_t->ElementsNum());
  inputs_->push_back(weight_t);

  std::vector<int> out_nhwc_dims = {1, 7, 3, 2};
  auto *out_t = new lite::Tensor(kNumberTypeFloat, out_nhwc_dims, schema::Format_NHWC, lite::Tensor::Category::VAR);
  out_t->MallocData();
  outputs_->push_back(out_t);

  *correct = reinterpret_cast<float *>(malloc(out_t->ElementsNum() * sizeof(float))); /* nc4hw4 */
  float nchw_co[] = {9.005795,   15.341887,   6.091704,    13.748293,  -7.92756,   10.232557,  9.045886,
                     33.1299,    8.5707,      5.318199,    -14.367487, 10.22495,   -2.5882099, -0.12742424,
                     1.195263,   6.469591,    9.609164,    6.112072,   16.333368,  -4.87735,   -8.439645,
                     -11.827093, -12.340071,  -2.6368382,  -14.432123, -8.483799,  -12.28651,  0.80561405,
                     11.332421,  -0.43688506, -3.476327,   -4.587028,  -1.9491882, -3.3619316, -15.831648,
                     -10.517606, -9.204161,   -0.15148449, 1.5822954,  -10.122691, -4.7448387, 3.99177};
  PackNCHWToNHWCFp32(nchw_co, *correct, out_t->Batch(), out_t->Width() * out_t->Height(), out_t->Channel());

  conv_param->kernel_h_ = conv_param->kernel_w_ = 3;
  conv_param->stride_h_ = conv_param->stride_w_ = 2;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->pad_u_ = conv_param->pad_l_ = 1;
  return out_t->ElementsNum();
}

TEST_F(TestDeConvolutionFp32, DeConvTest2) {
  std::vector<lite::Tensor *> inputs_;
  std::vector<lite::Tensor *> outputs_;
  auto deconv_param = new ConvParameter();
  float *correct;
  int total_size = DeConvTestInit2(&inputs_, &outputs_, deconv_param, &correct);
  auto *ctx = new lite::InnerContext;
  ctx->thread_num_ = 1;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *deconv =
    new kernel::DeConvolutionCPUKernel(reinterpret_cast<OpParameter *>(deconv_param), inputs_, outputs_, ctx, nullptr);

  deconv->Init();
  deconv->Run();
  ASSERT_EQ(0, CompareOutputData(reinterpret_cast<float *>(outputs_[0]->MutableData()), correct, total_size, 0.0001));

  delete deconv;
  for (auto t : inputs_) delete t;
  for (auto t : outputs_) delete t;
  free(correct);
}

int DeConvTestInit3(std::vector<lite::Tensor *> *inputs_, std::vector<lite::Tensor *> *outputs_,
                    ConvParameter *conv_param, float **correct) {
  std::vector<int> in_dims_nhwc = {1, 3, 3, 2};
  auto *in_t = new lite::Tensor(kNumberTypeFloat, in_dims_nhwc, schema::Format_NHWC, lite::Tensor::Category::VAR);
  in_t->MallocData();
  float in_nchw[] = {0.10411751, 0.24034509, 0.71456534, 0.75286126, 0.9778457,  0.21043599,
                     0.26498786, 0.6701024,  0.9744634,  0.49075702, 0.03877404, 0.48646277,
                     0.5473929,  0.32438126, 0.87553847, 0.75820315, 0.86666644, 0.4852329};
  PackNCHWToNHWCFp32(in_nchw, reinterpret_cast<float *>(in_t->MutableData()), in_t->Batch(),
                     in_t->Width() * in_t->Height(), in_t->Channel());
  inputs_->push_back(in_t);

  std::vector<int> w_dims_nhwc = {2, 2, 2, 2};
  auto *weight_t =
    new lite::Tensor(kNumberTypeFloat, w_dims_nhwc, schema::Format_NHWC, lite::Tensor::Category::CONST_TENSOR);
  weight_t->MallocData();
  float w_nchw[] = {-0.108016446, -0.44254777, 0.29249913, 0.18764605, 1.1250675,   0.29441583,
                    -0.34362152,  0.7557833,   0.16503833, 0.2418737,  -0.26612744, 0.5072577,
                    -0.4284475,   0.2215941,   0.9273913,  0.34634787};
  PackNCHWToNHWCFp32(w_nchw, weight_t->MutableData(), weight_t->Batch(), weight_t->Width() * weight_t->Height(),
                     weight_t->Channel());
  inputs_->push_back(weight_t);

  std::vector<int> out_dims_nhwc = {1, 9, 9, 2};
  auto *out_t = new lite::Tensor(kNumberTypeFloat, out_dims_nhwc, schema::Format_NC4HW4, lite::Tensor::Category::VAR);
  out_t->MallocData();
  outputs_->push_back(out_t);

  *correct = reinterpret_cast<float *>(malloc(out_t->ElementsNum() * sizeof(float)));
  float nchw_co[] = {0.069747314,  0.0, 0.072624244, -0.019562019, 0.0, -0.096985765, 0.0031001933, 0.0, -0.19856673,
                     0.0,          0.0, 0.0,         0.0,          0.0, 0.0,          0.0,          0.0, 0.0,
                     -0.100149624, 0.0, 0.26847753,  0.059981894,  0.0, 0.06476824,   0.07954865,   0.0, 0.38084733,
                     0.009019416,  0.0, -0.20077711, -0.05208808,  0.0, -0.35428414,  0.12176686,   0.0, 0.11864175,
                     0.0,          0.0, 0.0,         0.0,          0.0, 0.0,          0.0,          0.0, 0.0,
                     0.074535,     0.0, 0.4189407,   0.19969228,   0.0, 0.3480338,    -0.17145246,  0.0, 0.4836111,
                     0.09650954,   0.0, 0.06611961,  0.0706511,    0.0, -0.08692852,  -0.02517605,  0.0, -0.31388155,
                     0.0,          0.0, 0.0,         0.0,          0.0, 0.0,          0.0,          0.0, 0.0,
                     -0.12426994,  0.0, 0.43432832,  -0.034639344, 0.0, 0.5653653,    0.15589589,   0.0, 0.42899233,
                     -0.0931244,   0.0, 0.1394027,   0.2537918,    0.0, 0.0793535,    0.5955104,    0.0, 0.31817663,
                     0.0,          0.0, 0.0,         0.0,          0.0, 0.0,          0.0,          0.0, 0.0,
                     0.41934675,   0.0, 0.24866292,  -0.04662904,  0.0, 0.1950781,    0.2056013,    0.0, 0.7085419,
                     0.6124906,    0.0, 0.34295332,  0.96116215,   0.0, 0.35977423,   -0.1383676,   0.0, 0.25596985,
                     0.0,          0.0, 0.0,         0.0,          0.0, 0.0,          0.0,          0.0, 0.0,
                     0.24894807,   0.0, 0.7585884,   -0.03518048,  0.0, 0.8513882,    0.73965645,   0.0, 0.46228492,
                     -0.026721025, 0.0, 0.24602996,  0.38258934,   0.0, 0.38933694,   0.88844025,   0.0, 0.3944222,
                     0.0,          0.0, 0.0,         0.0,          0.0, 0.0,          0.0,          0.0, 0.0,
                     0.6120955,    0.0, 0.46287543,  0.57347727,   0.0, 0.80662024,   0.11515418,   0.0, 0.90454257};
  PackNCHWToNHWCFp32(nchw_co, *correct, out_t->Batch(), out_t->Width() * out_t->Height(), out_t->Channel());

  conv_param->kernel_h_ = conv_param->kernel_w_ = 2;
  conv_param->stride_h_ = conv_param->stride_w_ = 3;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 2;
  conv_param->pad_u_ = conv_param->pad_l_ = 0;
  return out_t->ElementsNum();
}

TEST_F(TestDeConvolutionFp32, DeConvTest3) {
  std::vector<lite::Tensor *> inputs_;
  std::vector<lite::Tensor *> outputs_;
  auto deconv_param = new ConvParameter();
  float *correct;
  int total_size = DeConvTestInit3(&inputs_, &outputs_, deconv_param, &correct);
  auto *ctx = new lite::InnerContext;
  ctx->thread_num_ = 2;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *deconv =
    new kernel::DeConvolutionCPUKernel(reinterpret_cast<OpParameter *>(deconv_param), inputs_, outputs_, ctx, nullptr);

  deconv->Init();
  deconv->Run();
  ASSERT_EQ(0, CompareOutputData(reinterpret_cast<float *>(outputs_[0]->MutableData()), correct, total_size, 0.0001));

  delete deconv;
  for (auto t : inputs_) delete t;
  for (auto t : outputs_) delete t;
  free(correct);
}

int DeConvTestInit4(std::vector<lite::Tensor *> *inputs_, std::vector<lite::Tensor *> *outputs_,
                    ConvParameter *conv_param, float **correct) {
  size_t buffer_size;
  std::vector<int> in_nhwc_dims = {1, 300, 300, 30};
  auto *in_t = new lite::Tensor(kNumberTypeFloat, in_nhwc_dims, schema::Format_NHWC, lite::Tensor::Category::VAR);
  in_t->MallocData();
  std::string in_nhwc_path = "./deconv/deconv_fp32_nhwc_input1.bin";
  auto in_nhwc = reinterpret_cast<float *>(mindspore::lite::ReadFile(in_nhwc_path.c_str(), &buffer_size));
  memcpy(in_t->MutableData(), in_nhwc, buffer_size);
  inputs_->push_back(in_t);

  std::vector<int> w_nhwc_dims = {30, 3, 3, 40};
  auto *weight_t =
    new lite::Tensor(kNumberTypeFloat, w_nhwc_dims, schema::Format_NHWC, lite::Tensor::Category::CONST_TENSOR);
  weight_t->MallocData();
  std::string weight_path = "./deconv/deconv_fp32_nchw_weight1.bin";
  auto weight_nchw = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &buffer_size));
  PackNCHWToNHWCFp32(weight_nchw, weight_t->MutableData(), weight_t->Batch(), weight_t->Width() * weight_t->Height(),
                     weight_t->Channel());
  inputs_->push_back(weight_t);

  auto *bias_t = new lite::Tensor(kNumberTypeFloat, {40}, schema::Format_NHWC, lite::Tensor::Category::CONST_TENSOR);
  bias_t->MallocData();
  std::string bias_path = "./deconv/deconv_fp32_nchw_bias1.bin";
  auto bias = mindspore::lite::ReadFile(bias_path.c_str(), &buffer_size);
  memcpy(bias_t->MutableData(), bias, buffer_size);
  inputs_->push_back(bias_t);

  std::vector<int> out_nhwc_dims = {1, 302, 302, 40};
  auto *out_t = new lite::Tensor(kNumberTypeFloat, out_nhwc_dims, schema::Format_NHWC, lite::Tensor::Category::VAR);
  out_t->MallocData();
  outputs_->push_back(out_t);

  std::string out_path = "./deconv/deconv_fp32_nchw_output1.bin";
  auto out_nchw = mindspore::lite::ReadFile(out_path.c_str(), &buffer_size);
  *correct = reinterpret_cast<float *>(malloc(buffer_size));
  PackNCHWToNHWCFp32(out_nchw, *correct, out_t->Batch(), out_t->Width() * out_t->Height(), out_t->Channel());

  conv_param->kernel_h_ = conv_param->kernel_w_ = 3;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->pad_u_ = conv_param->pad_l_ = 0;
  conv_param->act_type_ = ActType_No;

  return out_t->ElementsNum();
}

TEST_F(TestDeConvolutionFp32, DeConvTest4) {
  std::vector<lite::Tensor *> inputs_;
  std::vector<lite::Tensor *> outputs_;
  auto deconv_param = new ConvParameter();
  float *correct;
  int total_size = DeConvTestInit4(&inputs_, &outputs_, deconv_param, &correct);
  auto *ctx = new lite::InnerContext;
  ctx->thread_num_ = 2;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *deconv =
    new kernel::DeConvolutionCPUKernel(reinterpret_cast<OpParameter *>(deconv_param), inputs_, outputs_, ctx, nullptr);

  deconv->Init();
  deconv->Run();
  ASSERT_EQ(0, CompareOutputData(reinterpret_cast<float *>(outputs_[0]->MutableData()), correct, total_size, 0.0001));

  /* running warm up */
  for (int i = 0; i < 0; i++) {
    deconv->Run();
  }

  /* running time cost */
  int loop_count = 1;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    deconv->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  uint64_t time_avg = cost / loop_count;
  printf("deconv fp32 average time : %f ms\n", time_avg / 1000.0f);

  delete deconv;
  for (auto t : inputs_) delete t;
  for (auto t : outputs_) delete t;
  free(correct);
}
}  // namespace mindspore
