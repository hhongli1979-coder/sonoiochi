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

#include "deparser/caffe_deconvolution_deparser.h"
#include <memory>
#include <vector>
#include "ops/fusion/conv2d_transpose_fusion.h"

namespace mindspore {
namespace lite {
STATUS CaffeDeconvolutionDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                           const PrimitivePtr &prim, const CNodePtrList &output_cnodes) {
  auto deconv_prim = utils::cast<std::shared_ptr<mindspore::ops::Conv2dTransposeFusion>>(prim);
  MS_ASSERT(deconv_prim != nullptr);
  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Deconvolution");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto conv_param = layer_param->mutable_convolution_param();
  conv_param->set_num_output(deconv_prim->get_out_channel());
  //    conv_param->set_bias_term(false);
  auto pad = deconv_prim->get_pad_list();
  auto kernel_size = deconv_prim->get_kernel_size();
  auto stride = deconv_prim->get_stride();
  auto dilation = deconv_prim->get_dilation();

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
  conv_param->set_pad_h(pad[0]);
  conv_param->set_pad_w(pad[2]);

  conv_param->set_group(deconv_prim->get_group());
  conv_param->add_dilation(dilation[0]);

  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }

  return RET_OK;
}
CaffeNodeDeparserRegistrar g_caffeDeconvolutionDeparser("Conv2dTransposeFusion", new CaffeDeconvolutionDeparser());
}  // namespace lite
}  // namespace mindspore
