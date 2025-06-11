/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/onnx/onnx_tree_ensemble_classifier_parser.h"
#include <vector>
#include <memory>
#include "ops/fusion/tree_ensemble_classifier.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr OnnxTreeEnsembleClassifierParser::Parse(const onnx::GraphProto &onnx_graph, const onnx::NodeProto &onnx_node) {
  std::cout << "OnnxTreeEnsembleClassifierParser::Parse begin.\n";
  auto prim = std::make_unique<ops::TreeEnsembleClassifier>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);

  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    const auto &attribute_name = onnx_node_attr.name();
    std::cout << "get attr " << attribute_name << "\n";
    if (attribute_name == "class_ids" || attribute_name == "class_nodeids" || attribute_name == "class_treeids" ||
        attribute_name == "classlabels_int64s" || attribute_name == "nodes_falsenodeids" || attribute_name == "nodes_featureids" ||
        attribute_name == "nodes_missing_value_tracks_true" || attribute_name == "nodes_nodeids" || attribute_name == "nodes_treeids" ||
        attribute_name == "nodes_truenodeids") {
      auto size = onnx_node_attr.ints_size();
      std::vector<int64_t> ids;
      ids.resize(size);
      for (auto i = 0; i < size; ++i) {
        ids[i] = onnx_node_attr.ints(i);
      }
      if (attribute_name == "class_ids") {
        prim->set_class_ids(ids);
      } else if (attribute_name == "class_nodeids") {
        prim->set_class_nodeids(ids);
      } else if (attribute_name == "class_treeids") {
        prim->set_class_treeids(ids);
      } else if (attribute_name == "classlabels_int64s") {
        prim->set_classlabels_int64s(ids);
      } else if (attribute_name == "nodes_falsenodeids") {
        prim->set_nodes_falsenodeids(ids);
      } else if (attribute_name == "nodes_featureids") {
        prim->set_nodes_featureids(ids);
      } else if (attribute_name == "nodes_missing_value_tracks_true") {
        prim->set_nodes_missing_value_tracks_true(ids);
      } else if (attribute_name == "nodes_nodeids") {
        prim->set_nodes_nodeids(ids);
      } else if (attribute_name == "nodes_treeids") {
        prim->set_nodes_treeids(ids);
      } else if (attribute_name == "nodes_truenodeids") {
        prim->set_nodes_truenodeids(ids);
      }

    } else if (attribute_name == "class_weights" || attribute_name == "nodes_values") {
      auto size = onnx_node_attr.floats_size();
      std::vector<float> buf;
      buf.resize(size);
      for (auto i = 0; i < size; ++i) {
        buf[i] = onnx_node_attr.floats(i);
      }
      if (attribute_name == "class_weights") {
        prim->set_class_weights(buf);
      } else if (attribute_name == "nodes_values") {
        prim->set_nodes_values(buf);
      }
    } else if (attribute_name == "nodes_modes") {
      auto size = onnx_node_attr.strings_size();
      std::vector<std::string> nodes_modes_strs;
      nodes_modes_strs.resize(size);
      for (auto i = 0; i < size; ++i) {
        nodes_modes_strs[i] = onnx_node_attr.strings(i);
      }
      prim->set_nodes_modes(nodes_modes_strs);
    } else if (attribute_name == "post_transform") {
      prim->set_post_transform(onnx_node_attr.s());
    }
  }
  std::cout << "OnnxTreeEnsembleClassifierParser::Parse end.\n";
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxTreeEnsembleClassifierParser("TreeEnsembleClassifier", new OnnxTreeEnsembleClassifierParser());
}  // namespace lite
}  // namespace mindspore
