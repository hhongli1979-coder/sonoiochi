/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "tools/converter/legacy_optimizer/graph/same_parallel_node_merge_pass.h"
#include "src/common/log_adapter.h"
#include "src/common/utils.h"
#include "schema/inner/model_generated.h"
namespace {
static std::vector<mindspore::schema::PrimitiveType> notMergeNodeTypes{mindspore::schema::PrimitiveType_Merge,
                                                                       mindspore::schema::PrimitiveType_Switch,
                                                                       mindspore::schema::PrimitiveType_Partial};
}
namespace mindspore {
namespace lite {
void SameParallelNodeMergePass::MergeNode(const std::vector<bool> &delete_nodes, schema::MetaGraphT *graph,
                                          std::vector<std::vector<uint32_t>> *output_nodes, const CNodeT *a,
                                          CNodeT *b) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(output_nodes != nullptr);
  MS_ASSERT(a != nullptr);
  MS_ASSERT(b != nullptr);
  MS_ASSERT(a->outputIndex.size() == b->outputIndex.size());
  for (size_t i = 0; i < b->outputIndex.size(); ++i) {
    auto &ref_node_ids = output_nodes->at(b->outputIndex[i]);
    for (auto ref_node_id : ref_node_ids) {
      if (delete_nodes[ref_node_id]) {
        continue;
      }
      auto ref_node = graph->nodes[ref_node_id].get();
      for (size_t j = 0; j < ref_node->inputIndex.size(); ++j) {
        if (ref_node->inputIndex[j] == b->outputIndex[i]) {
          ref_node->inputIndex[j] = a->outputIndex[i];
          output_nodes->at(a->outputIndex[i]).push_back(ref_node_id);
        }
      }
    }
  }
}

bool SameParallelNodeMergePass::IsSamePrimitive(CNodeT *a, CNodeT *b) {
  MS_ASSERT(a != nullptr);
  MS_ASSERT(b != nullptr);
  if (a->primitive->value.type == b->primitive->value.type) {
    flatbuffers::FlatBufferBuilder fbb1;
    flatbuffers::FlatBufferBuilder fbb2;
    fbb1.Finish(a->primitive->value.Pack(fbb1));
    fbb2.Finish(b->primitive->value.Pack(fbb2));
    if (fbb1.GetSize() == fbb2.GetSize()) {
      if (memcmp(fbb1.GetBufferPointer(), fbb2.GetBufferPointer(), fbb1.GetSize()) == 0) {
        return true;
      }
    }
  }
  return false;
}

bool SameParallelNodeMergePass::Merge(const std::vector<int> &sub_graph_ids,
                                      std::vector<std::vector<uint32_t>> *output_nodes, schema::MetaGraphT *graph,
                                      std::vector<bool> *delete_nodes, std::vector<bool> *delete_tensors) {
  bool changed = false;
  for (size_t i = 0; i < graph->allTensors.size(); ++i) {
    if (delete_tensors->at(i)) {
      continue;
    }
    auto &output_node = output_nodes->at(i);
    std::vector<bool> vis(output_node.size(), false);
    for (size_t j = 0; j < output_node.size(); ++j) {
      auto nodej = graph->nodes[output_node[j]].get();
      MS_ASSERT(nodej != nullptr);
      if (vis[j] || delete_nodes->at(output_node[j]) || IsContain(notMergeNodeTypes, nodej->primitive->value.type)) {
        continue;
      }
      vis[j] = true;
      for (size_t t = j + 1; t < output_node.size(); ++t) {
        auto nodet = graph->nodes[output_node[t]].get();
        MS_ASSERT(nodet != nullptr);
        // two nodes must belong to same subgraph
        if (vis[t] || delete_nodes->at(output_node[t]) || nodet->inputIndex != nodej->inputIndex ||
            sub_graph_ids[output_node[j]] != sub_graph_ids[output_node[t]]) {
          continue;
        }
        // if node's output tensor is graph's output tensor, not merge
        bool have_output_tensor = false;
        auto sub_graph = graph->subGraph[sub_graph_ids[output_node[t]]].get();
        for (auto index : nodet->outputIndex) {
          if (IsContain(sub_graph->outputIndices, index)) {
            have_output_tensor = true;
            break;
          }
        }
        if (have_output_tensor) {
          continue;
        }
        if (nodej->outputIndex.size() == nodet->outputIndex.size() && IsSamePrimitive(nodej, nodet)) {
          vis[t] = true;
          changed = true;
          MergeNode(*delete_nodes, graph, output_nodes, nodej, nodet);
          delete_nodes->at(output_node[t]) = true;
          for (auto output_index : nodet->outputIndex) {
            delete_tensors->at(output_index) = true;
          }
        }
      }
    }
  }
  return changed;
}

STATUS SameParallelNodeMergePass::UpdateIndexes(const std::map<uint32_t, uint32_t> &node_index_map,
                                                const std::map<uint32_t, uint32_t> &tensor_index_map,
                                                schema::SubGraphT *sub_graph) {
  MS_ASSERT(sub_graph != nullptr);
  std::vector<uint32_t> subgraph_new_nodes;
  std::vector<uint32_t> subgraph_new_tensor_indexes;
  std::vector<uint32_t> subgraph_new_input_indexes;
  std::vector<uint32_t> subgraph_new_output_indexes;
  for (auto node_index : sub_graph->nodeIndices) {
    if (node_index_map.find(node_index) != node_index_map.end()) {
      subgraph_new_nodes.emplace_back(node_index_map.at(node_index));
    }
  }
  sub_graph->nodeIndices.swap(subgraph_new_nodes);
  for (auto tensor_index : sub_graph->tensorIndices) {
    if (tensor_index_map.find(tensor_index) != tensor_index_map.end()) {
      subgraph_new_tensor_indexes.emplace_back(tensor_index_map.at(tensor_index));
    }
  }
  sub_graph->tensorIndices.swap(subgraph_new_tensor_indexes);
  for (auto tensor_index : sub_graph->inputIndices) {
    if (tensor_index_map.find(tensor_index) != tensor_index_map.end()) {
      subgraph_new_input_indexes.emplace_back(tensor_index_map.at(tensor_index));
    }
  }
  sub_graph->inputIndices.swap(subgraph_new_input_indexes);
  for (auto tensor_index : sub_graph->outputIndices) {
    if (tensor_index_map.find(tensor_index) != tensor_index_map.end()) {
      subgraph_new_output_indexes.emplace_back(tensor_index_map.at(tensor_index));
    }
  }
  sub_graph->outputIndices.swap(subgraph_new_output_indexes);
  return RET_OK;
}

STATUS SameParallelNodeMergePass::Run(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);
  // each node's subgraph index
  std::vector<int> sub_graph_ids(graph->nodes.size(), -1);
  // whether a node should be remove
  std::vector<bool> delete_nodes(graph->nodes.size(), false);
  // each tensor's output node(with only one input)
  std::vector<std::vector<uint32_t>> output_nodes(graph->allTensors.size());
  // whether a tensor should be removed
  std::vector<bool> delete_tensors(graph->allTensors.size(), false);
  for (size_t i = 0; i < graph->subGraph.size(); ++i) {
    auto &sub_graph = graph->subGraph[i];
    for (auto &node_index : sub_graph->nodeIndices) {
      if (node_index >= graph->nodes.size() || sub_graph_ids[node_index] != -1) {
        MS_LOG(ERROR) << "node index error or one node in multi subgraphs";
        return RET_ERROR;
      }
      sub_graph_ids[node_index] = i;
      auto &node = graph->nodes[node_index];
      for (size_t j = 0; j < node->inputIndex.size(); ++j) {
        uint32_t tensor_index = node->inputIndex[j];
        output_nodes[tensor_index].push_back(node_index);
      }
    }
  }

  while (true) {
    auto changed = Merge(sub_graph_ids, &output_nodes, graph, &delete_nodes, &delete_tensors);
    if (!changed) {
      break;
    }
  }

  // update nodes, tensors and all indexes
  std::vector<std::unique_ptr<CNodeT>> new_nodes;
  std::map<uint32_t, uint32_t> node_index_map;
  std::vector<std::unique_ptr<TensorT>> new_all_tensors;
  std::map<uint32_t, uint32_t> tensor_index_map;
  for (size_t i = 0; i < delete_nodes.size(); ++i) {
    if (!delete_nodes[i]) {
      node_index_map[i] = new_nodes.size();
      new_nodes.emplace_back(std::move(graph->nodes[i]));
    }
  }
  for (size_t i = 0; i < delete_tensors.size(); ++i) {
    if (!delete_tensors[i]) {
      tensor_index_map[i] = new_all_tensors.size();
      new_all_tensors.emplace_back(std::move(graph->allTensors[i]));
    }
  }
  graph->nodes.swap(new_nodes);
  graph->allTensors.swap(new_all_tensors);
  for (size_t i = 0; i < graph->nodes.size(); ++i) {
    auto &input_indexes = graph->nodes[i]->inputIndex;
    for (size_t j = 0; j < input_indexes.size(); ++j) {
      graph->nodes[i]->inputIndex[j] = tensor_index_map[graph->nodes[i]->inputIndex[j]];
    }
    auto &output_indexes = graph->nodes[i]->outputIndex;
    for (size_t j = 0; j < output_indexes.size(); ++j) {
      graph->nodes[i]->outputIndex[j] = tensor_index_map[graph->nodes[i]->outputIndex[j]];
    }
  }
  // update all subgraphs
  for (size_t i = 0; i < graph->subGraph.size(); ++i) {
    UpdateIndexes(node_index_map, tensor_index_map, graph->subGraph[i].get());
  }

  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
