#include "graph.h"
#include <iostream>
#include <fstream>
#include "core/ir/dtype/type_id.h"
#include "topological.h"
#include "inner_allocator.h"

TGraph::TGraph(const MetaGraph *graph) : graph_(graph) {
  for (int i = 0; i < graph->nodes()->size(); i++) {
    auto node = graph->nodes()->Get(i);
    for (int j = 0; j < node->inputIndex()->size(); j++) {
      auto t = node->inputIndex()->Get(j);
      map_in_[t].push_back(node);
      map_in_i_[t].push_back(i);
    }
    for (int j = 0; j < node->outputIndex()->size(); j++) {
      auto t = node->outputIndex()->Get(j);
      map_out_[j].push_back(node);
      map_out_i_[j].push_back(i);
    }
  }
  InitRefCount();
}

void TGraph::InitRefCount() {
  for (int i = 0; i < graph_->allTensors()->size(); i++) {
    tensor_refcount.push_back(map_in_[i].size());
  }
}



void TGraph::TopologicalSortNodes1(std::vector<const CNode *> *nodes) {
  TopoGraph g(nodes->size());
  for (int i = 0; i < nodes->size(); i++) {
    auto node = nodes->at(i);
    for (int j = 0; j < node->outputIndex()->size(); j++) {
      auto t_idx = node->outputIndex()->Get(j);
      for (int k = 0; k < map_in_i_[t_idx].size(); k++) {
        // std::cout << i << "->" << map_in_i_[t_idx].at(k) << "\n";
        g.addEdge(i, map_in_i_[t_idx].at(k));
      }
    }
  }
  nodes->clear();
  auto node_idx = g.topologicalSort();
  for(auto idx: node_idx) {
    auto node = graph_->nodes()->Get(idx);
    nodes->push_back(node);
  }
}

int TGraph::TopologicalSortNodes(std::vector<CNode *> *nodes) {
  auto old_nodes = *nodes;
  nodes->clear();
  std::queue<const CNode *> node_queue;
  for (auto node : old_nodes) {
    if (node->inputIndex()->size() == 0) {
      node_queue.push(node);
      nodes->emplace_back(node);
    }
  }
  while (!node_queue.empty()) {
    auto cur_node = node_queue.front();
    node_queue.pop();
    auto next_tensors_index = cur_node->outputIndex();
    for (int i = 0; i < next_tensors_index->size(); i++) {
      for (int j = 0; j < map_out_[i].size(); j++) {
        auto next_node = map_out_[i].at(j);
        auto in_nodes_index = next_node->inputIndex();
        if (IsContain<CNode *>(*nodes, const_cast<CNode *>(next_node))) {
          std::cout << "TopologicalSortKernels failed, loop exist";
          return -1;
        }
        bool contain = true;
        for (int i = 0; i < in_nodes_index->size(); i++) {
          auto in_node = map_in_[i].at(0);
          contain = contain && IsContain(*nodes, const_cast<CNode *>(in_node));
        }
        if (contain) { 
        node_queue.push(next_node);
        // nodes->emplace_back(next_node);
        }
      }
    }
  }
  if (nodes->size() != old_nodes.size()) {
    std::cout << "TopologicalSortKernels failed, kernels size before sort: " << old_nodes.size()
              << ", kernels size after sort: " << nodes->size();
    return -1;
  }
  return 0;
}

size_t TGraph::tensor_size(const Tensor *t) {
  size_t res = 1;
  if (t->dims()) {
  for (int i = 0; i < t->dims()->size(); i++) {
    res *= t->dims()->Get(i);
  }
  }
  switch (t->dataType()) {
    case mindspore::kNumberTypeFloat32:
      res *= sizeof(float);
      break;
    case mindspore::kNumberTypeInt8:
      break;
    case mindspore::kNumberTypeUInt8:
      break;
    case mindspore::kNumberTypeInt32:
      res *= sizeof(int);
      break;
    default:
      std::cout << "unsupported size"
                << "\n";
      assert(1);
  }
  return res;
}

void TGraph::MemoryTest1(const std::vector<const CNode *> &nodes, std::string file_name) {
  mindspore::DefaultAllocator d1;
  std::ofstream dumpfile;
  if (file_name != "") {
     dumpfile.open(file_name);
  }
  for (auto node : nodes) {
    for (int i = 0; i < node->outputIndex()->size(); i++) {
      auto t_idx = node->outputIndex()->Get(i);
      const Tensor *t = graph_->allTensors()->Get(t_idx);
      if (t->nodeType() == 2) {
        d1.Malloc(tensor_size(t));
        dumpfile << "malloc " << t->name()->c_str() << " " << tensor_size(t) << "\n";
      }
    }
    for (int i = 0; i < node->inputIndex()->size(); i++) {
      auto t_idx = node->inputIndex()->Get(i);
      const Tensor *t = graph_->allTensors()->Get(t_idx);
      tensor_refcount[t_idx] -= 1;
      if ((t->nodeType() == 2) && (tensor_refcount[t_idx] == 0)) {
        d1.Free(tensor_size(t));
        dumpfile << "free " << t->name()->c_str() << " " << tensor_size(t) << "\n";
      }
    }
  }
  dumpfile.close();
  std::cout << "memory consumption default allocator: " << d1.total_malloc() << "\n";
}
