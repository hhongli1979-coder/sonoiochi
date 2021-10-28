#include "export.hpp"
#include "topological.hpp"
#include "ops.hpp"
#include "src/common/utils.h"
#include "src/common/log.h"
#include "nnacl/tensor_c.h"
#include "nnacl/infer/common_infer.h"
#include "nnacl/conv_parameter.h"
#include "ir/dtype/type_id.h"
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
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
    graph_->addEdge(itr->id(), e->id());
    vertex_[itr->id()] = itr;
  });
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

std::unique_ptr<schema::CNodeT> Export::ConvNode(ConvM *conv,std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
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
  convNode->name = conv->name();
  convNode->inputIndex = inputIndex;
  convNode->outputIndex = outputIndex;
  return convNode;
}


std::unique_ptr<schema::TensorT> Export::CreateTensor(std::string name, int type,int data_type, const std::vector<int32_t> dims, std::vector<uint8_t> &data) {
  auto tensorT = std::make_unique<schema::TensorT>();
  tensorT->nodeType = type;
  tensorT->dims = dims;
  tensorT->format = schema::Format_NHWC ;
  tensorT->name = name;
  tensorT->refCount = 0;
  tensorT->offset = 0;
  tensorT->dataType =data_type;
  tensorT->enableHuffmanCode = false;
  if (tensorT->nodeType == lite::NodeType_ValueNode) {
      tensorT->data = data;
  }
  return tensorT;
}

void Export::TensorT2TensorC(schema::TensorT *src, TensorC *dst ) {
  dst->is_ready_ = true;
  dst->format_ = src->format;
  dst->data_ = src->data.data();
  dst->data_type_ = src->dataType;
  dst->shape_size_ = src->dims.size();
  if (dst->shape_size_ > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "tensor shape size " << dst->shape_size_ << " is larger than max shape size " << MAX_SHAPE_SIZE;
    return RET_ERROR;
  }
  for (size_t i = 0; i < dst->shape_size_; i++) {
    dst->shape_[i] = src->shape().at(i);
  }
  return RET_OK;
}



 {

}



void Export::MakeMs(EXPR *expr) {
  auto res = Sort(expr);
  
  
  
  
  for (auto idx : res) {
    auto e = vertex_[idx];
    std::cout << e->id() << " " << e->name() << std::endl;
    for (auto i:graph_->GetOutputs(idx)) {
      input_list_[i].push_back(idx);
    }  
    switch (e->node_->primitive()) {
      case OP_INPUT:
          break;
      case OP_CONV:
      
      case OP_RELU:
      case OP_DENSE:
      case OP_ADD:
      case OP_SOFTMAXCE:
      break;
    }
    }
  }
