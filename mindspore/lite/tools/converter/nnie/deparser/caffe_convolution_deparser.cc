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

#include "tools/converter/nnie/deparser/caffe_convolution_deparser.h"
#include <memory>
#include <string>
#include <vector>
#include "tools/optimizer/common/gllo_utils.h"
#include "src/param_value_lite.h"
#include "ops/fusion/conv2d_fusion.h"

namespace mindspore {
namespace lite {
STATUS CaffeConvolutionDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                         const PrimitivePtr &prim) {
  auto conv_prim = utils::cast<std::shared_ptr<mindspore::ops::Conv2DFusion>>(prim);
  MS_ASSERT(conv_prim != nullptr);
  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Convolution");
  //  bool is_depth_wise =
  //    conv_prim->GetAttr(ops::kIsDepthWise) != nullptr && GetValue<bool>(conv_prim->GetAttr(ops::kIsDepthWise));
  //  if (is_depth_wise) {
  //    layer_param->set_type("DepthwiseConv");
  //  }

  if (SetBottomTopLayer(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto conv_param = layer_param->mutable_convolution_param();
  conv_param->set_num_output(conv_prim->get_out_channel());
  //    conv_param->set_bias_term(false);
  auto pad = conv_prim->get_pad_list();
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
  if (pad[0] == pad[1]) {
    conv_param->add_pad(pad[0]);
  } else {
    conv_param->set_pad_h(pad[0]);
    conv_param->set_pad_w(pad[1]);
  }
  conv_param->set_group(conv_prim->get_group());
  conv_param->add_dilation(dilation[0]);

  // write blobs
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    AnfNodePtr input_node = cnode->input(i);
    if (utils::isa<CNode>(input_node)) {
      MS_LOG(INFO) << "cnode don't have blobs";
      continue;
    }
    if (utils::isa<ParameterPtr>(input_node)) {
      auto input_param_node = input_node->cast<ParameterPtr>();
      if (!input_param_node->has_default()) {
        MS_LOG(INFO) << "graph input don't have blobs";
        continue;
      }
      auto blob = layer_param->add_blobs();
      auto blob_shape = blob->mutable_shape();
      auto param_value = std::dynamic_pointer_cast<ParamValueLite>(input_param_node->default_param());
      if (param_value != nullptr && param_value->tensor_size() != 0) {
        auto raw_datas = static_cast<float *>(param_value->tensor_addr());
        auto elem_count = param_value->tensor_shape_size();
        auto dims = param_value->tensor_shape();
        for (int j = 0; j < elem_count; j++) {
          blob->add_data(raw_datas[j]);
        }
        for (auto &d : dims) {
          blob_shape->add_dim(d);
        }
      }
    }
  }

  return RET_OK;
}
CaffeNodeDeparserRegistrar g_caffeConvolutionDeparser("Conv2DFusion", new CaffeConvolutionDeparser());
}  // namespace lite
}  // namespace mindspore
