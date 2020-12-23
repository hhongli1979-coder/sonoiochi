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
#ifndef ENABLE_X86_64_SSE
#include "backend/kernel_compiler/cpu/mkldnn/conv2d_cpu_kernel.h"
#include <string>
#include <algorithm>
#include "utils/ms_utils.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
//void Conv2dCPUKernel::InitKernel(const CNodePtr &kernel_node) {
//  MS_EXCEPTION_IF_NULL(kernel_node);
//  src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
//  weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
//  dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
//  if (src_shape.size() != 4 || weight_shape.size() != 4) {
//    MS_LOG(EXCEPTION) << "conv2d only support nchw input!";
//  }
//  std::vector<size_t> kernel_size({weight_shape[2], weight_shape[3]});
//  size_t group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, GROUP));
//  if (group != 1) {
//    if (src_shape[1] % group != 0) {
//      MS_LOG(EXCEPTION) << "conv2d channels should be divided by group!";
//    }
//    weight_shape.insert(weight_shape.begin(), group);
//    weight_shape[1] = weight_shape[1] / group;
//  }
//  dnnl::memory::desc src_desc = GetDefaultMemDesc(src_shape);
//  dnnl::memory::desc weights_desc = GetDefaultMemDesc(weight_shape);
//  dnnl::memory::desc dst_desc = GetDefaultMemDesc(dst_shape);
//  std::vector<int> stride_ori;
//  std::vector<int> dilation_ori;
//  auto stride_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, STRIDE);
//  auto dilation_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, DILATION);
//  (void)std::transform(stride_me.begin(), stride_me.end(), std::back_inserter(stride_ori),
//                       [](const int64_t &value) { return static_cast<int>(value); });
//  (void)std::transform(dilation_me.begin(), dilation_me.end(), std::back_inserter(dilation_ori),
//                       [](const int64_t &value) { return static_cast<int>(value); });
//  if (stride_ori.size() != 4 || stride_ori[2] != stride_ori[3]) {
//    MS_LOG(EXCEPTION) << "conv2d only support equal stride, and stride must be 4d!";
//  }
//  if (stride_ori[0] != 1 || stride_ori[1] != 1) {
//    MS_LOG(EXCEPTION) << "conv2d stride only support 1 in N axis and C axis!";
//  }
//  if (dilation_ori.size() != 4 || dilation_ori[2] != 1 || dilation_ori[3] != 1) {
//    MS_LOG(EXCEPTION) << "conv2d dilation only support 1, and dilation must be 4d!";
//  }
//  if (dilation_ori[0] != 1 || dilation_ori[1] != 1) {
//    MS_LOG(EXCEPTION) << "conv2d dilation only support 1 in N axis and C axis!";
//  }
//  int stride = stride_ori[2];
//  int dilation = dilation_ori[2];
//  dnnl::memory::dims strides{stride, stride};
//  dnnl::memory::dims dilates{dilation - 1, dilation - 1};
//  std::vector<int> int_padding_l;
//  std::vector<int> int_padding_r;
//  const std::string pad_mode = AnfAlgo::GetNodeAttr<std::string>(kernel_node, PAD_MODE);
//  GetPadding(kernel_node, pad_mode, src_shape, kernel_size, stride, &int_padding_l, &int_padding_r);
//  if (int_padding_l.size() != 2 || int_padding_r.size() != 2) {
//    MS_LOG(EXCEPTION) << "get padding failed";
//  }
//  dnnl::memory::dims padding_l{int_padding_l[0], int_padding_l[1]};
//  dnnl::memory::dims padding_r{int_padding_r[0], int_padding_r[1]};
//  dnnl::convolution_forward::desc desc =
//    dnnl::convolution_forward::desc(dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_auto, src_desc,
//                                    weights_desc, dst_desc, strides, dilates, padding_l, padding_r);
//
//  auto prim_desc = dnnl::convolution_forward::primitive_desc(desc, MKLKernelEngine::Get().engine());
//  primitive_ = std::make_shared<dnnl::convolution_forward>(prim_desc);
//  AddArgument(DNNL_ARG_SRC, src_desc);
//  AddArgument(DNNL_ARG_WEIGHTS, weights_desc);
//  AddArgument(DNNL_ARG_DST, dst_desc);
//}
//
//bool Conv2dCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
//                             const std::vector<kernel::AddressPtr> & /*workspace*/,
//                             const std::vector<kernel::AddressPtr> &outputs) {
//  MS_LOG(INFO) << "src_shape:" << src_shape;
//  MS_LOG(INFO) << "weight_shape:" << weight_shape;
//  MS_LOG(INFO) << "dst_shape:" << dst_shape;
//
//  if (inputs.size() < 2 || outputs.empty()) {
//    MS_LOG(EXCEPTION) << "error input output size!";
//  }
//  SetArgumentHandle(DNNL_ARG_SRC, inputs[0]->addr);
//  SetArgumentHandle(DNNL_ARG_WEIGHTS, inputs[1]->addr);
//  SetArgumentHandle(DNNL_ARG_DST, outputs[0]->addr);
//  ExecutePrimitive();
//  return true;
//}

Conv2dCPUKernel::~Conv2dCPUKernel() {
  FreeTmpBuffer();
}
void Conv2dCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  group_size = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, GROUP));
  MS_LOG(INFO) <<"group_size:"<<group_size;
  ctx = session::Context::GetInstance();
  if (group_size == 1) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    MS_LOG(INFO) << "***************************src_shape:" << src_shape;
    MS_LOG(INFO) << "***************************weight_shape:" << weight_shape;
    MS_LOG(INFO) << "***************************dst_shape:" << dst_shape;
    if (src_shape.size() != 4 || weight_shape.size() != 4) {
      MS_LOG(EXCEPTION) << "conv2d only support nchw input!";
    }
    std::vector<size_t> kernel_size({weight_shape[2], weight_shape[3]});
    size_t group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, GROUP));
    if (group != 1) {
      if (src_shape[1] % group != 0) {
        MS_LOG(EXCEPTION) << "conv2d channels should be divided by group!";
      }
      weight_shape.insert(weight_shape.begin(), group);
      weight_shape[1] = weight_shape[1] / group;
    }

    std::vector<int> stride_ori;
    std::vector<int> dilation_ori;
    auto stride_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, STRIDE);
    auto dilation_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, DILATION);
    (void)std::transform(stride_me.begin(), stride_me.end(), std::back_inserter(stride_ori),
                         [](const int64_t &value) { return static_cast<int>(value); });
    (void)std::transform(dilation_me.begin(), dilation_me.end(), std::back_inserter(dilation_ori),
                         [](const int64_t &value) { return static_cast<int>(value); });
    if (stride_ori.size() != 4 || stride_ori[2] != stride_ori[3]) {
      MS_LOG(EXCEPTION) << "conv2d only support equal stride, and stride must be 4d!";
    }
    if (stride_ori[0] != 1 || stride_ori[1] != 1) {
      MS_LOG(EXCEPTION) << "conv2d stride only support 1 in N axis and C axis!";
    }
    if (dilation_ori.size() != 4 || dilation_ori[2] != 1 || dilation_ori[3] != 1) {
      MS_LOG(EXCEPTION) << "conv2d dilation only support 1, and dilation must be 4d!";
    }
    if (dilation_ori[0] != 1 || dilation_ori[1] != 1) {
      MS_LOG(EXCEPTION) << "conv2d dilation only support 1 in N axis and C axis!";
    }
    int stride = stride_ori[2];
    int dilation = dilation_ori[2];
    MS_LOG(INFO) << "stride_ori[0]:" << stride_ori[0] << " stride_ori[1]:" << stride_ori[1]
                 << " stride_ori[2]:" << stride_ori[2] << " stride_ori[3]:" << stride_ori[3];
    MS_LOG(INFO) << "dilation_ori[0]:" << dilation_ori[0] << " dilation_ori[1]:" << dilation_ori[1]
                 << " dilation_ori[2]:" << dilation_ori[2] << " dilation_ori[3]:" << dilation_ori[3];
    std::vector<int> int_padding_l;
    std::vector<int> int_padding_r;
    const std::string pad_mode = AnfAlgo::GetNodeAttr<std::string>(kernel_node, PAD_MODE);
    GetPadding(kernel_node, pad_mode, src_shape, kernel_size, stride, &int_padding_l, &int_padding_r);
    if (int_padding_l.size() != 2 || int_padding_r.size() != 2) {
      MS_LOG(EXCEPTION) << "get padding failed";
    }

    thread_count_ = ctx->GetThreadCount();
    conv_param_ = reinterpret_cast<ConvParameter *>(malloc(sizeof(ConvParameter)));
    conv_param_->kernel_h_ = weight_shape[2];
    conv_param_->kernel_w_ = weight_shape[3];

    conv_param_->stride_h_ = stride;
    conv_param_->stride_w_ = stride;
    conv_param_->dilation_h_ = dilation;
    conv_param_->dilation_w_ = dilation;
    conv_param_->pad_u_ = int_padding_l[0];
    conv_param_->pad_d_ = int_padding_l[1];
    conv_param_->pad_l_ = int_padding_r[0];
    conv_param_->pad_r_ = int_padding_r[1];
    //  conv_param_->pad_u_ = int_padding_l[1];  // padding_l ([front, top] left) pad_u_ -> pad_up_
    //  conv_param_->pad_d_ = int_padding_r[1];  // padding_r ([back, bottom], right) pad_d_ ->pad_down_
    //  conv_param_->pad_l_ = int_padding_l[0];  // padding_l ([front, top] left) pad_l_ -> pad_left_
    //  conv_param_->pad_r_ = int_padding_r[0];  // padding_r ([back, bottom], right) pad_r_ ->pad_right_
    conv_param_->group_ = group;
    conv_param_->input_batch_ = src_shape[0];
    conv_param_->input_h_ = src_shape[2];
    conv_param_->input_w_ = src_shape[3];
    conv_param_->input_channel_ = src_shape[1];

    conv_param_->output_batch_ = dst_shape[0];
    conv_param_->output_h_ = dst_shape[2];
    conv_param_->output_w_ = dst_shape[3];
    conv_param_->output_channel_ = dst_shape[1];
    conv_param_->thread_num_ = ctx->GetThreadCount();
    conv_param_->op_parameter_.thread_num_ = ctx->GetThreadCount();

    int kernel_plane = conv_param_->kernel_h_ * conv_param_->kernel_w_;
    //#ifdef ENABLE_AVX
    const int oc_block = C16NUM;
    //#else
    //  const int oc_block = C8NUM;
    //#endif
    int oc_block_num = UP_ROUND(conv_param_->output_channel_, oc_block);
    int pack_weight_size = oc_block_num * conv_param_->input_channel_ * kernel_plane;

    packed_weight_ = reinterpret_cast<float *>(malloc(pack_weight_size * sizeof(float)));
    size_t cmp_size = 1;
    for (size_t i = 0; i < weight_shape.size(); ++i) {
      cmp_size = cmp_size * weight_shape[i];
    }
    weight_cmp_ = reinterpret_cast<float *>(malloc(cmp_size * sizeof(float)));
    if (packed_weight_ == nullptr || weight_cmp_ == nullptr ) {
      MS_LOG(ERROR) << "malloc packed weight failed.";
    }
    memset(packed_weight_, 0, pack_weight_size * sizeof(float));
    memset(weight_cmp_, 0, cmp_size * sizeof(float));

    bias_data_ = reinterpret_cast<float *>(malloc(oc_block_num * sizeof(float)));
    if (bias_data_ == nullptr) {
      MS_LOG(ERROR) << "malloc bias failed.";
    }
    memset(bias_data_, 0, oc_block_num * sizeof(float));

    // init temp buffer int in_channel = conv_param_->input_channel_;
    //#ifdef ENABLE_AVX
    int unit_size =
      conv_param_->kernel_h_ * conv_param_->kernel_w_ * conv_param_->input_channel_ * C6NUM * thread_count_;
    //#elif ENABLE_SSE
    //  int unit_size =
    //    conv_param_->kernel_h_ * conv_param_->kernel_w_ * conv_param_->input_channel_ * C4NUM * thread_count_;
    //#else
    //  int unit_size =
    //    conv_param_->kernel_h_ * conv_param_->kernel_w_ * conv_param_->input_channel_ * C12NUM * thread_count_;
    //#endif
    packed_input_ = reinterpret_cast<float *>(malloc(unit_size * sizeof(float)));
    if (packed_input_ == nullptr) {
      MS_LOG(ERROR) << "malloc packed input failed.";
      //    return false;
    }

    col_major_input_ = reinterpret_cast<float *>(malloc(unit_size * sizeof(float)));
    if (col_major_input_ == nullptr) {
      MS_LOG(ERROR) << "malloc col_major_input_ failed.";
      //    return false;
    }
  }  else  {
    MS_EXCEPTION_IF_NULL(kernel_node);
    src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    if (src_shape.size() != 4 || weight_shape.size() != 4) {
      MS_LOG(EXCEPTION) << "conv2d only support nchw input!";
    }
    std::vector<size_t> kernel_size({weight_shape[2], weight_shape[3]});
    size_t group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, GROUP));
    if (group != 1) {
      if (src_shape[1] % group != 0) {
        MS_LOG(EXCEPTION) << "conv2d channels should be divided by group!";
      }
      weight_shape.insert(weight_shape.begin(), group);
      weight_shape[1] = weight_shape[1] / group;
    }
    dnnl::memory::desc src_desc = GetDefaultMemDesc(src_shape);
    dnnl::memory::desc weights_desc = GetDefaultMemDesc(weight_shape);
    dnnl::memory::desc dst_desc = GetDefaultMemDesc(dst_shape);
    std::vector<int> stride_ori;
    std::vector<int> dilation_ori;
    auto stride_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, STRIDE);
    auto dilation_me = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, DILATION);
    (void)std::transform(stride_me.begin(), stride_me.end(), std::back_inserter(stride_ori),
                         [](const int64_t &value) { return static_cast<int>(value); });
    (void)std::transform(dilation_me.begin(), dilation_me.end(), std::back_inserter(dilation_ori),
                         [](const int64_t &value) { return static_cast<int>(value); });
    if (stride_ori.size() != 4 || stride_ori[2] != stride_ori[3]) {
      MS_LOG(EXCEPTION) << "conv2d only support equal stride, and stride must be 4d!";
    }
    if (stride_ori[0] != 1 || stride_ori[1] != 1) {
      MS_LOG(EXCEPTION) << "conv2d stride only support 1 in N axis and C axis!";
    }
    if (dilation_ori.size() != 4 || dilation_ori[2] != 1 || dilation_ori[3] != 1) {
      MS_LOG(EXCEPTION) << "conv2d dilation only support 1, and dilation must be 4d!";
    }
    if (dilation_ori[0] != 1 || dilation_ori[1] != 1) {
      MS_LOG(EXCEPTION) << "conv2d dilation only support 1 in N axis and C axis!";
    }
    int stride = stride_ori[2];
    int dilation = dilation_ori[2];
    dnnl::memory::dims strides{stride, stride};
    dnnl::memory::dims dilates{dilation - 1, dilation - 1};
    std::vector<int> int_padding_l;
    std::vector<int> int_padding_r;
    const std::string pad_mode = AnfAlgo::GetNodeAttr<std::string>(kernel_node, PAD_MODE);
    GetPadding(kernel_node, pad_mode, src_shape, kernel_size, stride, &int_padding_l, &int_padding_r);
    if (int_padding_l.size() != 2 || int_padding_r.size() != 2) {
      MS_LOG(EXCEPTION) << "get padding failed";
    }
    dnnl::memory::dims padding_l{int_padding_l[0], int_padding_l[1]};
    dnnl::memory::dims padding_r{int_padding_r[0], int_padding_r[1]};
    dnnl::convolution_forward::desc desc =
      dnnl::convolution_forward::desc(dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_auto, src_desc,
                                      weights_desc, dst_desc, strides, dilates, padding_l, padding_r);

    auto prim_desc = dnnl::convolution_forward::primitive_desc(desc, MKLKernelEngine::Get().engine());
    primitive_ = std::make_shared<dnnl::convolution_forward>(prim_desc);
    AddArgument(DNNL_ARG_SRC, src_desc);
    AddArgument(DNNL_ARG_WEIGHTS, weights_desc);
    AddArgument(DNNL_ARG_DST, dst_desc);
  }
}

int Conv2dCPUKernel::RunImpl(int task_id) {
  auto ori_input_data = src_ptr;
  auto output_addr = dst_ptr;
//  MS_LOG(INFO) <<"RunImpl id:"<< task_id;
  ConvFp32(ori_input_data, packed_input_, packed_weight_, reinterpret_cast<float *>(bias_data_), col_major_input_,
           output_addr, task_id, conv_param_);
  return 0;
}

int ConvolutionRun(void *cdata, int task_id) {
  auto conv = reinterpret_cast<Conv2dCPUKernel *>(cdata);
  auto t1 = std::chrono::steady_clock::now();
  auto error_code = conv->RunImpl(task_id);
  auto t2 = std::chrono::steady_clock::now();
  MS_LOG(INFO) <<"task_id "<< task_id <<" ConvolutionRun time:" << std::chrono::duration<double, std::micro>(t2 - t1).count();
  if (error_code != 0) {
    MS_LOG(ERROR) << "Convolution Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return -1;
  }
  return 0;
}

void Conv2dCPUKernel::FreeTmpBuffer() {
  if (packed_input_ != nullptr) {
    free(packed_input_);
    packed_input_ = nullptr;
  }
  if (col_major_input_ != nullptr) {
    free(col_major_input_);
    col_major_input_ = nullptr;
  }
  if (packed_weight_ != nullptr) {
    free(packed_weight_);
    packed_weight_ = nullptr;
  }
//  if (weight_cmp_ != nullptr) {
//    free(weight_cmp_);
//    weight_cmp_ = nullptr;
//  }
  if (bias_data_ != nullptr) {
    free(bias_data_);
    bias_data_ = nullptr;
  }
}

bool Conv2dCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspace*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
//  std::string txt;
  MS_LOG(INFO)<<"src_shape:"<<src_shape;
  MS_LOG(INFO)<<"weight_shape:"<<weight_shape;
  MS_LOG(INFO)<<"dst_shape:"<<dst_shape;
//  MS_LOG(INFO)<<"group:"<<conv_param_->group_;
//  MS_LOG(INFO)<<"input_batch_:"<<conv_param_->input_batch_;
//  MS_LOG(INFO)<<"output_batch_:"<<conv_param_->output_batch_;
  MS_LOG(INFO)<<"group_size:"<<group_size;
  auto t0 = std::chrono::steady_clock::now();
  auto t1 = std::chrono::steady_clock::now();
  auto t2 = std::chrono::steady_clock::now();
  if (group_size == 1) {
    if (inputs.size() < 2 || outputs.empty()) {
      MS_LOG(EXCEPTION) << "error input output size!";
    }
    src_ptr = reinterpret_cast<float *>(inputs[0]->addr);
    auto origin_weight = reinterpret_cast<float *>(inputs[1]->addr);
    dst_ptr = reinterpret_cast<float *>(outputs[0]->addr);

//    size_t cmp_size = 1;
//    for (size_t i = 0; i < weight_shape.size(); ++i) {
//      cmp_size = cmp_size * weight_shape[i];
//    }
//    bool same = memcmp(weight_cmp_, origin_weight, cmp_size * sizeof(float));
//    if(!same) {
      int kernel_plane = conv_param_->kernel_h_ * conv_param_->kernel_w_;
      t1 = std::chrono::steady_clock::now();
      RowMajor2Col16Major(origin_weight, packed_weight_, conv_param_->output_channel_,
                          conv_param_->input_channel_ * kernel_plane);
      t2 = std::chrono::steady_clock::now();
      MS_LOG(INFO) << "RowMajor2Col16Major cost time:" << std::chrono::duration<double, std::micro>(t2 - t1).count();
//      txt = "RowMajor2Col16Major cost time:" + std::to_string(std::chrono::duration<double, std::micro>(t2 - t1).count());
//      ctx->AddLog(txt);
//      memcpy(weight_cmp_, origin_weight, cmp_size * sizeof(float));
//    }

    t1 = std::chrono::steady_clock::now();
    //auto ctx = session::Context::GetInstance();
    auto ret = ParallelLaunch(ctx->GetThreadPoolPtr(), ConvolutionRun, this, thread_count_);
    t2 = std::chrono::steady_clock::now();
    MS_LOG(INFO) << "Convolution cost time:" << std::chrono::duration<double, std::micro>(t2 - t1).count();
//    txt = "Convolution cost time:" + std::to_string(std::chrono::duration<double, std::micro>(t2 - t1).count());
//    ctx->AddLog(txt);
    if (ret != 0) {
      MS_LOG(ERROR) << "conv error error_code[" << ret << "]";
      return false;
    }
  } else {
    if (inputs.size() < 2 || outputs.empty()) {
      MS_LOG(EXCEPTION) << "error input output size!";
    }
    SetArgumentHandle(DNNL_ARG_SRC, inputs[0]->addr);
    SetArgumentHandle(DNNL_ARG_WEIGHTS, inputs[1]->addr);
    SetArgumentHandle(DNNL_ARG_DST, outputs[0]->addr);
    ExecutePrimitive();
  }

  // run code
  t2 = std::chrono::steady_clock::now();
  double dr_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
  MS_LOG(INFO) << "Conv2d operator total cost time:" << dr_us;
//  txt = "Conv2d operator total cost time:" + std::to_string(std::chrono::duration<double, std::micro>(t2 - t0).count());
//  ctx->AddLog(txt);
  return true;
}
}  // namespace kernel
}  // namespace mindspore
#endif