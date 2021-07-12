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

#include "deparser/caffe_convolution_deparser.h"
#include <memory>
#include <vector>
#include "ops/fusion/conv2d_fusion.h"
#include "common/utils.h"

namespace mindspore {
namespace lite {
STATUS CaffeConvolutionDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                         const PrimitivePtr &prim, const CNodePtrList &output_cnodes) {
  auto conv_prim = utils::cast<std::shared_ptr<mindspore::ops::Conv2DFusion>>(prim);
  MS_ASSERT(conv_prim != nullptr);
  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  auto conv_param = layer_param->mutable_convolution_param();

  if (conv_prim->GetAttr(ops::kIsDepthWise) != nullptr && GetValue<bool>(conv_prim->GetAttr(ops::kIsDepthWise))) {
    layer_param->set_type("DepthwiseConv");
  } else {
    layer_param->set_type("Convolution");
    conv_param->set_group(conv_prim->get_group());
  }

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  conv_param->set_num_output(conv_prim->get_out_channel());
  if (conv_prim->GetAttr("bias_term") != nullptr) {
    conv_param->set_bias_term(GetValue<bool>(conv_prim->GetAttr("bias_term")));
  }

  auto kernel_size = conv_prim->get_kernel_size();
  auto stride = conv_prim->get_stride();
  auto dilation = conv_prim->get_dilation();

  if (kernel_size[0] == kernel_size[1]) {
    conv_param->add_kernel_size(kernel_size[0]);
  } else {
    conv_param->set_kernel_h(kernel_size[0]);
    conv_param->set_kernel_w(kernel_size[1]);
  }
  if (stride[0] == stride[1]) {
    conv_param->add_stride(stride[0]);
  } else {
    conv_param->set_stride_h(stride[0]);
    conv_param->set_stride_w(stride[1]);
  }

  std::vector<int64_t> pad(4, 0);
  auto pad_mode = conv_prim->get_pad_mode();
  if (pad_mode == mindspore::SAME) {
    std::vector<int64_t> dims;
    nnie::GetShapeVectorFromCNode(cnode, &dims);
    auto output_h = ceil(static_cast<float>(dims[1]) / static_cast<float>(stride[0]));
    auto output_w = ceil(static_cast<float>(dims[3]) / static_cast<float>(stride[2]));
    int pad_h_all = ((output_h - 1) * stride[0] + (kernel_size[0] - 1) * dilation[0] + 1 - dims[1]);
    int pad_w_all = ((output_w - 1) * stride[2] + (kernel_size[2] - 1) * dilation[2] + 1 - dims[3]);
    if (pad_h_all < 0) {
      pad[0] = pad[2] = 0;
    } else {
      pad[0] = pad_h_all / 2;
      pad[2] = pad_h_all - pad[0];
    }
    if (pad_w_all < 0) {
      pad[0] = pad[2] = 0;
    } else {
      pad[0] = pad_w_all / 2;
      pad[2] = pad_w_all - pad[2];
    }
  } else {
    pad = conv_prim->get_pad_list();
  }
  conv_param->set_pad_h(pad[0]);
  conv_param->set_pad_w(pad[2]);

  conv_param->add_dilation(dilation[0]);

  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeConvolutionDeparser("Conv2DFusion", new CaffeConvolutionDeparser());
CaffeNodeDeparserRegistrar g_caffeDepthwiseConvDeparser("DepthwiseConv", new CaffeConvolutionDeparser());
}  // namespace lite
}  // namespace mindspore
