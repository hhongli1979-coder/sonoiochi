//
// Created by jojo on 1/23/21.
//

#include "bucket.h"

#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore::device {
void Bucket::Init(const NotNull<KernelGraphPtr> &graph, void *stream, void *event) {
  MS_EXCEPTION_IF_NULL(stream);
  MS_EXCEPTION_IF_NULL(event);
  stream_ = stream;
  event_ = event;

  auto graph_output = graph->output();
  MS_EXCEPTION_IF_NULL(graph_output);
  if (!graph_output->isa<CNode>()) {
    MS_LOG(EXCEPTION) << "graph_output is not a CNode";
  }
  auto output_cnode = graph_output->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(output_cnode);
  auto make_tuple_node = output_cnode->input(1);
  MS_EXCEPTION_IF_NULL(make_tuple_node);
  auto node_name = AnfAlgo::GetCNodeName(make_tuple_node);
  if (node_name != prim::kPrimMakeTuple->name()) {
    MS_LOG(WARNING) << "Should be make_tuple, but got node name:" << node_name;
    return;
  }
  auto make_tuple_cnode = make_tuple_node->cast<CNodePtr>();
  auto input_size = make_tuple_cnode->size() - 1;
  for (size_t i = 0; i < input_size; ++i) {
    auto node_index = AnfAlgo::VisitKernel(make_tuple_cnode, i);
    auto address = AnfAlgo::GetOutputAddr(node_index.first, node_index.second);
    copy_address_list_.emplace_back(address);
    MS_LOG(INFO) << "Get node address of:" << node_index.first->fullname_with_scope() << " " << node_index.second;
  }
}

void Bucket::AllocateAllReduceAddr() {
  size_t total_size = 0;
  for (auto &addr : copy_address_list_) {
    total_size += addr->GetSize();
  }
}

void Bucket::DoAllReduce() {}

void Bucket::Release() {}
}  // namespace mindspore
