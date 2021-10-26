#include "export.hpp"
#include "topological.hpp"
#include "ops.hpp"
#include "src/common/log.h"
#include "include/errorcode.h"

using mindspore::lite::RET_OK;
using mindspore::lite::RET_ERROR;
constexpr static int kFmkVal = 3;

Export::~Export() {
    if (meta_graph_ != nullptr) {
        delete meta_graph_;
        meta_graph_ = nullptr;
    }
}


std::vector<int> Export::Sort(EXPR *expr) {
    graph_ = new TGraph(expr->id() + 1);
    vertex_.reserve(expr->id() + 1);
    vertex_[expr->id()] = expr;
    expr->Travers(expr, [&](EXPR *e, EXPR *itr) {
        graph_->addEdge(itr->id(),e->id());
        vertex_[itr->id()] = itr;});
   return graph_->topologicalSort();
}
int Export::ExportInit(const std::string model_name, std::string version) {
  auto meta_graph_ = new (std::nothrow) schema::MetaGraphT();
  if (meta_graph_ == nullptr) {
    MS_LOG(ERROR) << "cannot allocate meta_graph";
    return RET_ERROR;
  }
  auto sub_graph = std::make_unique<schema::SubGraphT>();
  if (sub_graph == nullptr) {
    MS_LOG(ERROR) << "cannot allocate SubGraphT";
    return RET_ERROR;
  }
  sub_graph->name = model_name + "_subgraph";
  meta_graph_->subGraph.emplace_back(std::move(sub_graph));
  meta_graph_->fmkType = kFmkVal;
  meta_graph_->name = model_name;
  meta_graph_->version = version;
  return RET_OK;
}

std::unique_ptr<schema::CNodeT> Export::ConvNode(EXPR *expr) {
  ConvM *conv = static_cast<ConvM *>(expr->node_);
  auto convNode = std::make_unique<schema::CNodeT>();
  convNode->primitive = std::make_unique<schema::PrimitiveT>();
  convNode->primitive->value.type = schema::PrimitiveType_Conv2DFusion;
  auto prim1 = new schema::Conv2DFusionT;
  prim1->pad_mode = schema::PadMode_SAME;
  prim1->format = schema::Format_NHWC;
  prim1->stride = conv->stride_;
  prim1->kernel_size = conv->kernel_size_;
  prim1->dilation = conv->diletion_;
  prim1->out_channel = conv->out_channel_;
  prim1->in_channel = conv->in_channel_;
  convNode->primitive->value.value = prim1;
  convNode->name = expr->name();
  return convNode;

}




 void Export::MakeMs(EXPR *expr) {
    auto res = Sort(expr);
    for (auto idx : res) {
        auto e = vertex_[idx];
        std::cout << e->id() << " " << e->name() << std::endl; 
    }

}