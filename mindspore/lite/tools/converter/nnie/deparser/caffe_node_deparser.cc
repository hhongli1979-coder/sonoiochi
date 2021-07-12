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

#include "deparser/caffe_node_deparser.h"
#include <memory>
#include <string>
#include "base/core_ops.h"
#include "common/utils.h"

namespace mindspore {
namespace lite {
STATUS CaffeNodeDeparser::SetBottomTopLayer(const CNodePtr &cnode, caffe::LayerParameter *layer_param,
                                            const CNodePtrList &output_cnodes) {
  // set bottom
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    auto input_anode = cnode->input(i);
    MS_ASSERT(input_anode != nullptr);
    if (utils::isa<ParameterPtr>(input_anode)) {
      auto param_node = input_anode->cast<ParameterPtr>();
      if (param_node != nullptr && !param_node->has_default()) {  // graph input
        layer_param->add_bottom(input_anode->fullname_with_scope());
      }
    } else if (utils::isa<CNodePtr>(input_anode)) {
      auto input_cnode = input_anode->cast<CNodePtr>();
      if (input_cnode == nullptr) {
        MS_LOG(ERROR) << "input node must be cnode.";
        return RET_ERROR;
      }
      auto top_name = nnie::GetNameByAttr(input_cnode, lite::kTopName);
      if (!top_name.empty()) {
        auto pos = top_name.rfind("_report");
        if (pos != std::string::npos && pos == top_name.size() - 7) {
          top_name.replace(pos, 7, "");
        }
        layer_param->add_bottom(top_name);
      } else {
        MS_LOG(ERROR) << "get attr name failed. " << input_cnode->fullname_with_scope();
        return RET_ERROR;
      }
    }
  }

  // set top
  for (const auto &output_cnode : output_cnodes) {
    if (nnie::CheckPrimitiveType(output_cnode, prim::kPrimTupleGetItem)) {  // multi different output
      auto top_name = nnie::GetNameByAttr(output_cnode, lite::kTopName);
      if (!top_name.empty()) {
        layer_param->add_top(top_name);
      } else {
        MS_LOG(ERROR) << "get attr name failed. " << output_cnode->fullname_with_scope();
        return RET_ERROR;
      }
    } else {  // single output
      auto top_name = nnie::GetNameByAttr(cnode, lite::kTopName);
      if (!top_name.empty()) {
        layer_param->add_top(top_name);
        return RET_OK;
      } else {
        MS_LOG(ERROR) << "get attr name failed. " << cnode->fullname_with_scope();
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

STATUS AddBlob(const CNodePtr &cnode, caffe::LayerParameter *layer_param) {
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    AnfNodePtr input_node = cnode->input(i);
    if (utils::isa<mindspore::CNode>(input_node)) {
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
      auto param_value = std::dynamic_pointer_cast<tensor::Tensor>(input_param_node->default_param());
      if (param_value != nullptr && param_value->DataSize() != 0) {
        auto raw_datas = static_cast<float *>(param_value->data_c());
        auto elem_count = param_value->DataSize();
        auto dims = param_value->shape_c();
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

STATUS SubDeparserAddBlob(const CNodePtr &cnode, caffe::LayerParameter *layer_param) {
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    AnfNodePtr input_node = cnode->input(i);
    if (utils::isa<mindspore::CNode>(input_node)) {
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
      auto param_value = std::dynamic_pointer_cast<tensor::Tensor>(input_param_node->default_param());
      if (param_value != nullptr && param_value->DataSize() != 0) {
        auto raw_datas = static_cast<float *>(param_value->data_c());
        std::vector<int64_t> dims;
        nnie::GetShapeVectorFromCNode(cnode, &dims);
        for (int j = 0; j < dims[1]; j++) {
          blob->add_data(-raw_datas[j]);
        }
        blob_shape->add_dim(dims[1]);
      }
    }
  }
  return RET_OK;
}

STATUS DivDeparserAddBlob(const CNodePtr &cnode, caffe::LayerParameter *layer_param) {
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    AnfNodePtr input_node = cnode->input(i);
    if (utils::isa<mindspore::CNode>(input_node)) {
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
      auto param_value = std::dynamic_pointer_cast<tensor::Tensor>(input_param_node->default_param());
      if (param_value != nullptr && param_value->DataSize() != 0) {
        auto raw_datas = static_cast<float *>(param_value->data_c());
        std::vector<int64_t> dims;
        nnie::GetShapeVectorFromCNode(cnode, &dims);
        for (int j = 0; j < dims[1]; j++) {
          blob->add_data(1.0 / raw_datas[j]);
        }
        blob_shape->add_dim(dims[1]);
      }
    }
  }
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
