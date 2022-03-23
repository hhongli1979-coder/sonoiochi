#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <queue>
#include <algorithm>
#include <cstdlib>
#include <getopt.h>
#include <map>
#include <cmath>

#include "schema/model_generated.h"
#include "schema/ops_generated.h"
#include "core/ir/dtype/type_id.h"
#include "graph.h"

using namespace mindspore::schema;

#define PRINT_NODE(name) \
case PrimitiveType_##name : \
    Print(node->primitive()->value_as_##name()); \
    break;

#define PRINT_ATTR(x, name) std::cout << #name << ": " << PrintAttr(x->name()) << "\n"

#define ATTR_TEMPLATE(name) \
template<>   \
std::string Graph::PrintAttr<name>(const name v) { \
  std::stringstream s; \
  s << EnumName##name(v); \
  return s.str(); \
}


class Graph {
  public:
  int Import(std::string file_name);
  void Dump();
  void createDot(std::fstream &outs);
  bool g_verbose = false;
  private:
  template <typename T>
  void PrintTensorVal(const Tensor *tensor, int size, int length = 0);
  template<typename T>
  std::string PrintAttr(const T *v);
  template<typename T>
  std::string PrintAttr(const T v);
  std::string fmt_tensor(int num);
  std::string tensor_dimention(int index);
  std::string TensorType(int type);
  std::string data_type_str(int datatype);
  void printSubGraph(const SubGraph *sg);
  void printNode(const CNode *node, uint32_t index);
  void printTensor(const Tensor *tensor, uint32_t index);
  std::string tensor_name(int index) { 
    return graph_->allTensors()->Get(index)->name()->str();
    }
  std::string trim(std::string name) { 
    return name.substr(name.find_last_of("/") + 1); 
  } 
  bool is_input(int num);
  template <typename T>
  void Print(const T *element);
  const MetaGraph *graph_;
  const std::string g_empty="";
  private:
  std::unordered_map<uint32_t, std::vector<uint32_t>> tensor_input_;
  std::unordered_map<uint32_t, std::vector<uint32_t>> tensor_output_;
};


template<>
std::string Graph::PrintAttr<flatbuffers::Vector<int64_t>>(const flatbuffers::Vector<int64_t> *v) {
  std::stringstream s;
  if (v != nullptr)  {
    for (int i=0; i<v->size(); i++) {
      s << v->Get(i) << " ";
    }
    return s.str();
  }
  return "Attr not exist";
}
template<typename T>
std::string Graph::PrintAttr(const T v) {
  std::stringstream s;
  s << v;
  return s.str();
}
template<>
std::string Graph::PrintAttr<bool>(const bool v) {
  std::stringstream s;
  if (v) s << "true";
  else s << "false";
  return s.str();
}



ATTR_TEMPLATE(PadMode)
ATTR_TEMPLATE(ActivationType)
ATTR_TEMPLATE(Format)
ATTR_TEMPLATE(QuantType)
ATTR_TEMPLATE(RoundMode)

template <typename T>
void Graph::PrintTensorVal(const Tensor *tensor, int size, int length) {
  const T *data = reinterpret_cast<const T *>(tensor->data()->data());
  for (int i = 0; i < size; i++) std::cout << data[i] << " ";
  std::cout << "\n";
  T sum = 0;
  T power = 0;
  T max, min;
  if (length > 0) {
    max = data[0];
    min = data[0];
    for (int i = 0; i < length; i++) {
      sum += data[i];
      power += data[i] * data[i];
      if (max > data[i]) max = data[i];
      if (min < data[i]) min = data[i];
    }
    std::cout << "checksum:" << sum << "\n";
    if constexpr (std::is_same<T,float>::value) {
    if (length > 0) {
    auto mean = sum/length;
    std::cout << "mean:" << mean << std::endl;
    std::cout << "std:"   << std::sqrt(power/length-mean*mean) << std::endl;
    std::cout << "max:" << max << std::endl;
    std::cout << "min:" << min << std::endl;
    }
  }
}
}


std::string Graph::TensorType(int type) {
  std::string res;
  switch (type) {
    case 0:
      res = "ValueNode";
      break;
    case 1:
      res = "ParamNode";
      break;
    case 2:
      res = "CNode";
      break;
    default:
      res = std::to_string(type);
  }
  return res;
}

std::string Graph::data_type_str(int datatype) {
  std::string res;
  switch (datatype) {
    case mindspore::kNumberTypeFloat32:
      res = "Float32";
      break;
    case mindspore::kNumberTypeInt8:
      res = "int8";
      break;
    case mindspore::kNumberTypeUInt8:
      res = "uint8";
      break;
    case mindspore::kNumberTypeInt32:
      res = "int32";
      break;
    default:
      res = std::to_string(datatype);
  }
  return res;
}

std::string Graph::fmt_tensor(int num) {
  auto tensor = graph_->allTensors()->Get(num);
  return PrintAttr(tensor->format());
}

bool Graph::is_input(int num) {
  for (int i = 0; i < graph_->inputIndex()->size(); i++) {
    if (num == graph_->inputIndex()->Get(i)) return true;
  }
  return false;
}


std::string Graph::tensor_dimention(int index) {
  std::string dim_str;
  const Tensor *tensor = graph_->allTensors()->Get(index);
  if (tensor->dims()) {
    size_t length = tensor->dims()->size();
    for (int i = 0; i < length - 1; i++) {
      dim_str += std::to_string(tensor->dims()->Get(i)) + "x";
    }
    if (length > 0) {
      dim_str += std::to_string(tensor->dims()->Get(length - 1));
    }
  }
  return dim_str;
}

void Graph::createDot(std::fstream &outs) {
  std::map<int, std::string> tree_out;
  std::map<int, std::string> tree_in;
  outs << "digraph " << '"' << "fb" << '"' << " {\n";

  for (int i = 0; i < graph_->nodes()->size(); i++) {
    auto node = graph_->nodes()->Get(i);
    for (int j = 0; j < node->outputIndex()->size(); j++) tree_out[node->outputIndex()->Get(j)] = node->name()->str();
    for (int j = 0; j < node->inputIndex()->size(); j++) tree_in[node->inputIndex()->Get(j)] = node->name()->str();
    outs << "\"" << node->name()->str() << "\"[label=\"" << EnumNamePrimitiveType(node->primitive()->value_type())
         << "\"]\n";
  }

  for (int i = 0; i < graph_->nodes()->size(); i++) {
    auto node = graph_->nodes()->Get(i);
    std::string node_name = node->name()->str();
    for (int j = 0; j < node->inputIndex()->size(); j++) {
      int in = node->inputIndex()->Get(j);
      auto it = tree_out.find(in);
      if (tree_out.find(in) == tree_out.end()) {
        std::string color = "";
        if (is_input(in)) color = "color=\"red\"";
        outs << "\"" << tensor_name(in) << "\" [shape=box " << color << " label=\"" << in << "\\n"
             << fmt_tensor(in) << "\"]\n";
        outs << "\"" << tensor_name(in) << "\"";
      } else {
        outs << "\"" << it->second << "\"";
      }
      outs << "->\"" << node_name << "\" [label=\"" << in << " "
           << "[" << tensor_dimention(in) << "]"
           << "\"]\n";
    }
    // find all output without node
    for (int j = 0; j < node->outputIndex()->size(); j++) {
      int out = node->outputIndex()->Get(j);
      if (tree_in.find(out) == tree_in.end()) {
        outs << "\"" << out << "\" [shape=box]\n";
        outs << '"' << node_name << "\"->\"" << out << "\"\n";
      }
    }
  }

  outs << "}\n";
}

template<>
void Graph::Print<Conv2DFusion>(const Conv2DFusion *c) {
  PRINT_ATTR(c, in_channel);
  PRINT_ATTR(c, out_channel);
  PRINT_ATTR(c, kernel_size);
  PRINT_ATTR(c,stride);
  PRINT_ATTR(c,dilation);
  PRINT_ATTR(c,pad_mode);
  PRINT_ATTR(c,pad_list);
  PRINT_ATTR(c,mode);
  PRINT_ATTR(c,group);
}
template<>
void Graph::Print<MatMulFusion>(const MatMulFusion *m) {
  PRINT_ATTR(m, transpose_a);
  PRINT_ATTR(m, transpose_b);
}
template<>
void Graph::Print<FusedBatchNorm>(const FusedBatchNorm *m) {
  PRINT_ATTR(m, epsilon);
  PRINT_ATTR(m, momentum);
  PRINT_ATTR(m, mode);
}
template<>
void Graph::Print<Activation>(const Activation *m) {
  PRINT_ATTR(m,activation_type);
  PRINT_ATTR(m,alpha);
  PRINT_ATTR(m, min_val);
  PRINT_ATTR(m, max_val);
  PRINT_ATTR(m, approximate);
}

template<>
void Graph::Print<Adam>(const Adam *m) {
  PRINT_ATTR(m,use_locking);
  PRINT_ATTR(m,use_nesterov);
}

template<>
void Graph::Print<ReduceFusion>(const ReduceFusion *m) {
  PRINT_ATTR(m,keep_dims);
  PRINT_ATTR(m,mode);
  PRINT_ATTR(m,reduce_to_end);
  PRINT_ATTR(m,coeff);
}
template<>
void Graph::Print<Conv2DBackpropFilterFusion>(const Conv2DBackpropFilterFusion *m) {
   PRINT_ATTR(m,format);
   PRINT_ATTR(m,kernel_size);
   PRINT_ATTR(m,stride);
   PRINT_ATTR(m, dilation);
   PRINT_ATTR(m,pad_mode);
   PRINT_ATTR(m,pad_list);
   PRINT_ATTR(m, mode);
   PRINT_ATTR(m, group);
   PRINT_ATTR(m, in_channel);
   PRINT_ATTR(m, out_channel);
   PRINT_ATTR(m, activation_type);
}

template<>
void Graph::Print<MaxPoolFusion>(const MaxPoolFusion *m) {
   PRINT_ATTR(m, format);
   PRINT_ATTR(m, kernel_size);
   PRINT_ATTR(m, strides);
   PRINT_ATTR(m, pad);
   PRINT_ATTR(m, pad_mode);
   PRINT_ATTR(m, round_mode);
   PRINT_ATTR(m, activation_type);
}


void Graph::printNode(const CNode *node, uint32_t node_index) {
  if (node->name())
   std::cout << "full name: " << node->name()->str() << "\n";
  else
   std::cout << "no name !\n";
  std::cout << "primitive: " << EnumNamePrimitiveType(node->primitive()->value_type()) << "\n";
  if (node->inputIndex()) {
    std::cout << "inputs:\n";
    for (int i = 0; i < node->inputIndex()->size(); i++) {
      auto index = node->inputIndex()->Get(i);
      tensor_input_[index].push_back(node_index);
      std::cout << " " << index;
      std::cout << " " << tensor_dimention(index);
      std::cout << "\n";
    }
  }
  if (node->outputIndex()) {
    std::cout << "outputs:\n";
    for (int i = 0; i < node->outputIndex()->size(); i++) {
      auto index = node->outputIndex()->Get(i);
      tensor_output_[index].push_back(node_index);
      std::cout << " " << index;
      std::cout << " " << tensor_dimention(index);
      std::cout << "\n";
    }
  }
  switch (node->primitive()->value_type()) {
    PRINT_NODE(Activation);
    PRINT_NODE(Adam);
    PRINT_NODE(Conv2DBackpropFilterFusion);
    PRINT_NODE(Conv2DFusion);
    PRINT_NODE(MatMulFusion);
    PRINT_NODE(FusedBatchNorm);
    PRINT_NODE(ReduceFusion);
    PRINT_NODE(MaxPoolFusion);

  }
   std::cout << "quantType: " << PrintAttr(node->quantType()) << "\n";
}

void Graph::printTensor(const Tensor *tensor, uint32_t tensor_index) {
  if (tensor->name())
  std::cout << "tensor name: " << tensor->name()->str() << "\n";
  else
   std::cout << "tensor has no name: \n" ;
  std::cout << "tensor type: " << TensorType(tensor->nodeType()) << "\n";
  std::cout << "format:" << PrintAttr(tensor->format()) << "\n";
  std::cout << "data type:" << data_type_str(tensor->dataType()) << "\n";
  std::cout << "ref count:" << tensor->refCount() << "\n";
  std::cout << "dim: ";
  auto dims = tensor->dims();
  if (dims != nullptr) {
    for (int i = 0; i < dims->size(); i++) {
      std::cout << " " << dims->Get(i);
    }
  } else {
    std::cout << "no dimention";
  }
  std::cout << "\n";
  int size = (tensor->data()) ? tensor->data()->size() : 0;
  int length = size / static_cast<int>(sizeof(float));
  int min = std::min(length, 10);
  std::cout << "size: " << size << std::endl;
  switch (tensor->dataType()) {
    case mindspore::kNumberTypeFloat32:
      PrintTensorVal<float>(tensor, min, length);
      break;
    case mindspore::kNumberTypeInt8:
      PrintTensorVal<int8_t>(tensor, min);
      break;
    case mindspore::kNumberTypeInt32:
      PrintTensorVal<int>(tensor, min);
      break;
  }
  auto quant_params = tensor->quantParams();
  if (quant_params && quant_params->size() > 0) {
    std::cout << "\nQuantParam: #" << quant_params->size() << std::endl;
    if (g_verbose) {
      for (int i = 0; i < quant_params->size(); i++) {
        std::cout << " zero point/scale/min/max=" << (*quant_params)[i]->zeroPoint() << "/"
                  << (*quant_params)[i]->scale() << "/";
        std::cout << (*quant_params)[i]->min() << "/" << (*quant_params)[i]->max() << std::endl;
      }
    }
    // std::vector<float> min; std::vector<float> max; std::vector<float> scale; std::vector<int64_t> zero_point;
    // QuantizationDetailsUnion details; int32_t quantized_dimension;
  }
  std::cout << "input to:";
  if (tensor_input_.find(tensor_index) != tensor_input_.end()) {
  for (auto i : tensor_input_[tensor_index]) std::cout << i << " ";
  }
  std::cout << "\noutput to:";
  if (tensor_output_.find(tensor_index) != tensor_output_.end()) {
  for (auto i : tensor_output_[tensor_index]) std::cout << i << " ";
  std::cout << std::endl;
  }
  std::cout << "\n";
}

void Graph::printSubGraph(const SubGraph *sg) {
  std::cout << "subgraph name:" << sg->name()->str() << "\n";
  std::cout << "inputIndices: #" << sg->inputIndices()->size() << "\n";
  for (int i = 0; i < sg->inputIndices()->size(); i++) {
    std::cout << sg->inputIndices()->Get(i) << " ";
  }
  std::cout << "\n";
  if (sg->outputIndices() != nullptr) {
    std::cout << "outputIndices: #" << sg->outputIndices()->size() << "\n";
    for (int i = 0; i < sg->outputIndices()->size(); i++) {
      std::cout << sg->outputIndices()->Get(i) << " ";
    }
  }
  std::cout << "\n";
  std::cout << "nodeIndices: #" << sg->nodeIndices()->size() << "\n";
  int min = std::min(static_cast<int>(sg->nodeIndices()->size()), 10);
  for (int i = 0; i < min; i++) {
    std::cout << sg->nodeIndices()->Get(i) << " ";
  }
  std::cout << "\n";
  std::cout << "tensorIndices: #" << sg->tensorIndices()->size() << "\n";
  // for (int i = 0; i < sg->tensorIndices()->size(); i++) {
  //   std::cout << sg->tensorIndices()->Get(i) << " ";
  // }
  // std::cout << "\n";
}

int Graph::Import(std::string file_name) {
  std::ifstream infile;
  infile.open(file_name, std::ios::binary | std::ios::in);
  if (!infile.good()) {
    std::cout << "cannot read " << file_name << "\n";
    return 1;
  }
  infile.seekg(0, std::ios::end);
  int length = infile.tellg();
  infile.seekg(0, std::ios::beg);
  char *data = new char[length];
  infile.read(data, length);
  infile.close();
  flatbuffers::Verifier verifier = flatbuffers::Verifier(reinterpret_cast<const uint8_t *>(data), length);
  bool res = VerifyMetaGraphBuffer(verifier);
  if (res != true) {
    std::cout << "fault file: " << file_name << "(" << length << ")\n";
    return 1;
  } else {
    std::cout << "verify pass file: " << file_name << "(" << length << ")\n";
  }
  graph_ = mindspore::schema::GetMetaGraph(data);
  return 0;
}

 void Graph::Dump() {
   std::cout << "network : \n ========= ";
  if (graph_->name() != nullptr)
    std::cout << "\nname :" << graph_->name()->str();
  std::cout << "\nformat: " << graph_->fmkType();
  std::cout << "\ninputs:";
  if (graph_->inputIndex() != nullptr) {
    std::cout << "#" << graph_->inputIndex()->size() << "\n";
    for (int i = 0; i < graph_->inputIndex()->size(); i++) {
      std::cout << " " << graph_->inputIndex()->Get(i);
    }
  } else {
    std::cout << " No inputs\n";
  }
  std::cout << "\noutputs:";
  if (graph_->outputIndex()) {
    std::cout << "#" << graph_->outputIndex()->size() << "\n";
    for (int i = 0; i < graph_->outputIndex()->size(); i++) {
      std::cout << " " << graph_->outputIndex()->Get(i);
    }
  };
  std::cout << "\n";
  std::cout << "print nodes \n====================\n";
  for (int i = 0; i < graph_->nodes()->size(); i++) {
    std::cout << "node #" << i << std::endl;
    auto node = graph_->nodes()->Get(i);
    printNode(node, i);
    std::cout << std::endl;
  }
  std::cout << "print tensors \n==================\n";
  for (int i = 0; i < graph_->allTensors()->size(); i++) {
    auto tensor = graph_->allTensors()->Get(i);
    std::cout << "tensor #" << i << "\n=============\n";
    printTensor(tensor,i);
  }
  std::cout << "print subgraphs \n==================\n";
  for (int i = 0; i < graph_->subGraph()->size(); i++) {
    auto subgraph = graph_->subGraph()->Get(i);
    std::cout << "subgraph #" << i << "\n=============\n";
    printSubGraph(subgraph);
 }
 }


int main(int argc, char **argv) {
  Graph graph;
  if (argc < 2) {
    std::cout << "please enter fb file \n";
    return -1;
  }
  if (argc > 2 && strcmp(argv[2], "-v") == 0) {
    graph.g_verbose = true;
  }
  auto res = graph.Import(argv[1]);
  if (res != 0) {
    std::cout << "failed to read file " << argv[1] << std::endl;
    return 1;
  }
  graph.Dump();
#if 0
  auto g = Graph(metaGraph);
  std::vector<const CNode *> nodes;
  for (int i = 0; i < metaGraph->nodes()->size(); i++) {
    nodes.push_back(metaGraph->nodes()->Get(i));
  }
  // g.TopologicalSortNodes1(&nodes);
  g.MemoryTest1(nodes, "memory.txt");
  std::fstream outs("graph.dot", std::ios::out);
  createDot(metaGraph, outs);
  #endif
  return 0;
}
