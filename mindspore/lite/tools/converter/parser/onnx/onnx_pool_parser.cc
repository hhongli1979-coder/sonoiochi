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

#include "tools/converter/parser/onnx/onnx_pool_parser.h"
#include <memory>
#include <vector>
#include "c_ops/fusion/avg_pool_fusion.h"
#include "c_ops/fusion/max_pool_fusion.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *OnnxPoolParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  mindspore::RoundMode roundMode = mindspore::RoundMode::FLOOR;
  mindspore::PadMode padMode = mindspore::PadMode::VALID;
  mindspore::Format format = mindspore::Format::NCHW;
  std::vector<int64_t> kernels;
  std::vector<int64_t> strides;
  std::vector<int64_t> pads;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    if (attribute_name == "kernel_shape") {
      if (onnx_node_attr.ints_size() == 2) {
        kernels.push_back(onnx_node_attr.ints(0));
        kernels.push_back(onnx_node_attr.ints(1));
      }
    }
    if (attribute_name == "strides") {
      if (onnx_node_attr.ints_size() == 2) {
        strides.push_back(onnx_node_attr.ints(0));
        strides.push_back(onnx_node_attr.ints(1));
      }
    }
    if (attribute_name == "auto_pad") {
      if (onnx_node_attr.s() == "SAME_UPPER") {
        padMode = mindspore::PadMode::SAME;
      } else if (onnx_node_attr.s() == "SAME_LOWER") {
        MS_LOG(ERROR) << "PadMode_SAME_LOWER is not supported now";
        return nullptr;
      }
    }
    if (attribute_name == "pads") {
      if (onnx_node_attr.ints_size() == 4) {
        padMode = mindspore::PadMode::PAD;
        pads.push_back(onnx_node_attr.ints(0));
        pads.push_back(onnx_node_attr.ints(2));
        pads.push_back(onnx_node_attr.ints(1));
        pads.push_back(onnx_node_attr.ints(3));
      }
    }
    if (attribute_name == "ceil_mode") {
      if (onnx_node_attr.i() == 0) {
        roundMode = mindspore::RoundMode::FLOOR;
      } else {
        roundMode = mindspore::RoundMode::CEIL;
      }
    }
    if (attribute_name == "dilations") {
      MS_LOG(ERROR) << "pooling op not support dilations now";
      return nullptr;
    }
  }

  if (strides.empty()) {
    strides.push_back(1);
    strides.push_back(1);
  }

  const auto &pool_type = onnx_node.op_type();
  if (pool_type == "MaxPool" || pool_type == "GlobalMaxPool") {
    auto primitive_c = new (std::nothrow) mindspore::MaxPoolFusion;
    if (primitive_c == nullptr) {
      MS_LOG(ERROR) << "new MaxPoolFusion failed";
      return nullptr;
    }
    primitive_c->set_pad_mode(padMode);
    primitive_c->set_kernel_size(kernels);
    primitive_c->set_strides(strides);
    primitive_c->set_format(format);
    primitive_c->set_pad(pads);
    primitive_c->set_round_mode(roundMode);
    if (pool_type == "GlobalMaxPool") {
      primitive_c->set_global(true);
    } else {
      primitive_c->set_global(false);
    }
    //    primitive_c->set_activation_type()?
    return primitive_c;
  } else if (pool_type == "AveragePool" || pool_type == "GlobalAveragePool" || pool_type == "Int8AveragePool") {
    auto primitive_c = new (std::nothrow) mindspore::AvgPoolFusion;
    if (primitive_c == nullptr) {
      MS_LOG(ERROR) << "new AvgPoolFusion failed";
      return nullptr;
    }
    primitive_c->set_pad_mode(padMode);
    primitive_c->set_kernel_size(kernels);
    primitive_c->set_strides(strides);
    primitive_c->set_format(format);
    primitive_c->set_pad(pads);
    primitive_c->set_round_mode(roundMode);
    if (pool_type == "GlobalAveragePool") {
      primitive_c->set_global(true);
    } else {
      primitive_c->set_global(false);
    }
    //    primitive_c->set_activation_type()?
    return primitive_c;
  } else {
    MS_LOG(ERROR) << "Pooling param`s PoolingMode is not MAX either AVE. MindSpore support MAX and AVE only.";
    return nullptr;
  }
}

OnnxNodeRegistrar g_onnxMaxPoolParser("MaxPool", new OnnxPoolParser());
OnnxNodeRegistrar g_onnxAveragePoolParser("AveragePool", new OnnxPoolParser());
OnnxNodeRegistrar g_onnxGlobalAveragePoolParser("GlobalAveragePool", new OnnxPoolParser());
OnnxNodeRegistrar g_onnxGlobalMaxPoolParser("GlobalMaxPool", new OnnxPoolParser());
OnnxNodeRegistrar g_onnxInt8AveragePoolParser("Int8AveragePool", new OnnxPoolParser());
}  // namespace lite
}  // namespace mindspore
