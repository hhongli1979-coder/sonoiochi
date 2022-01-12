#include <iostream>
#include <fstream>
#include <string>
#include <queue>
#include <algorithm>
#include <cstdlib>
#include <getopt.h>
#include <map>

#include "schema/model_generated.h"
#include "schema/ops_generated.h"
#include "core/ir/dtype/type_id.h"
#include "graph.h"

using namespace mindspore::schema;

#define PRINT_ATTR(x, name) std::cout << #name << ": " << x->name() << "\n";
static const std::string g_empty = "";
bool g_verbose = false;

template <typename T>
void PrintTensorVal(const Tensor *tensor, int size, int length = 0) {
  const T *data = reinterpret_cast<const T *>(tensor->data()->data());
  for (int i = 0; i < size; i++) std::cout << data[i] << " ";
  std::cout << "\n";
  T sum = 0;
  if (length > 0) {
    for (int i = 0; i < length; i++) {
      sum += data[i];
    }
    std::cout << "checksum:" << sum << "\n";
  }
}

std::string fmt_str(int fmt) {
  switch (fmt) {
    case Format_NCHW:
      return "nchw";
    case Format_NHWC:
      return "nhwc";
    case Format_CKHW:
      return "ckhw";
    case Format_KHWC:
      return "khwc";
    case Format_KCHW:
      return "kchw";
    default:
      return std::to_string(fmt);
  }
}

const std::string &QuantizationType(int type) {
  static std::vector<std::string> quant_names = {"QUANT_NONE",   "AwareTraining", "WeightQuant",
                                                 "PostTraining", "QUANT_WEIGHT",  "QUANT_ALL"};
  if (type >= QuantType_QUANT_NONE && type <= QuantType_QUANT_ALL) {
    return quant_names[type];
  }
  return g_empty;
}

std::string TensorType(int type) {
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

std::string data_type_str(int datatype) {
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

std::string fmt_str(const MetaGraph *graph, int num) {
  auto tensor = graph->allTensors()->Get(num);
  int fmt = tensor->format();
  return fmt_str(fmt);
}

static bool is_input(const MetaGraph *graph, int num) {
  for (int i = 0; i < graph->inputIndex()->size(); i++) {
    if (num == graph->inputIndex()->Get(i)) return true;
  }
  return false;
}

std::string tensor_name(const MetaGraph *graph, int index) { return graph->allTensors()->Get(index)->name()->str(); }

std::string tensor_dimention(const MetaGraph *graph, int index) {
  std::string dim_str;
  const Tensor *tensor = graph->allTensors()->Get(index);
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
std::string trim(std::string name) { return name.substr(name.find_last_of("/") + 1); }

void createDot(const MetaGraph *graph, std::fstream &outs) {
  std::map<int, std::string> tree_out;
  std::map<int, std::string> tree_in;
  outs << "digraph " << '"' << "fb" << '"' << " {\n";

  for (int i = 0; i < graph->nodes()->size(); i++) {
    auto node = graph->nodes()->Get(i);
    for (int j = 0; j < node->outputIndex()->size(); j++) tree_out[node->outputIndex()->Get(j)] = node->name()->str();
    for (int j = 0; j < node->inputIndex()->size(); j++) tree_in[node->inputIndex()->Get(j)] = node->name()->str();
    outs << "\"" << node->name()->str() << "\"[label=\"" << EnumNamePrimitiveType(node->primitive()->value_type())
         << "\"]\n";
  }

  for (int i = 0; i < graph->nodes()->size(); i++) {
    auto node = graph->nodes()->Get(i);
    std::string node_name = node->name()->str();
    for (int j = 0; j < node->inputIndex()->size(); j++) {
      int in = node->inputIndex()->Get(j);
      auto it = tree_out.find(in);
      if (tree_out.find(in) == tree_out.end()) {
        std::string color = "";
        if (is_input(graph, in)) color = "color=\"red\"";
        outs << "\"" << tensor_name(graph, in) << "\" [shape=box " << color << " label=\"" << in << "\\n"
             << fmt_str(graph, in) << "\"]\n";
        outs << "\"" << tensor_name(graph, in) << "\"";
      } else {
        outs << "\"" << it->second << "\"";
      }
      outs << "->\"" << node_name << "\" [label=\"" << in << " "
           << "[" << tensor_dimention(graph, in) << "]"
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

void printConvAttr(const Conv2DFusion *c) {
  PRINT_ATTR(c, group);
  PRINT_ATTR(c, in_channel);
  PRINT_ATTR(c, out_channel);
}

void printMatMulAttr(const MatMul *m) {
  PRINT_ATTR(m, transpose_a);
  PRINT_ATTR(m, transpose_b);
}

void printNode(const CNode *node) {
  std::cout << "full name: " << node->name()->str() << "\n";
  std::cout << "primitive: " << EnumNamePrimitiveType(node->primitive()->value_type()) << "\n";
  if (node->inputIndex()) {
    std::cout << "inputs:\n";
    for (int i = 0; i < node->inputIndex()->size(); i++) {
      std::cout << " " << node->inputIndex()->Get(i);
      std::cout << "\n";
    }
  }
  if (node->outputIndex()) {
    std::cout << "outputs:\n";
    for (int i = 0; i < node->outputIndex()->size(); i++) {
      std::cout << " " << node->outputIndex()->Get(i);
      std::cout << "\n";
    }
  }
  switch (node->primitive()->value_type()) {
    case PrimitiveType_Conv2DFusion:
      printConvAttr(node->primitive()->value_as_Conv2DFusion());
      break;
    case PrimitiveType_MatMul:
      printMatMulAttr(node->primitive()->value_as_MatMul());
      break;
  }
  if (node->quantType() > 0) {
    std::cout << "quantType: " << QuantizationType(node->quantType()).c_str() << "\n";
  }
}

void printTensor(const Tensor *tensor) {
  std::cout << "tensor name: " << tensor->name()->str() << "\n";
  std::cout << "tensor type: " << TensorType(tensor->nodeType()) << "\n";
  std::cout << "format:" << fmt_str(tensor->format()) << "\n";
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
  std::cout << "\n";
}

void printSubGraph(const SubGraph *sg) {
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

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cout << "please enter fb file \n";
    return -1;
  }
  if (argc > 2 && strcmp(argv[2], "-v") == 0) {
    g_verbose = true;
  }
  std::ifstream infile;
  infile.open(argv[1], std::ios::binary | std::ios::in);
  if (!infile.good()) {
    std::cout << "cannot read " << argv[1] << "\n";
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
    std::cout << "fault file: " << argv[1] << "(" << length << ")\n";
  } else {
    std::cout << "verify pass file: " << argv[1] << "(" << length << ")\n";
  }
  auto metaGraph = mindspore::schema::GetMetaGraph(data);

  std::cout << "network : \n ========= ";
  if (metaGraph->name() != nullptr)
    std::cout << "\nname :" << metaGraph->name()->str();
  std::cout << "\nformat: " << metaGraph->fmkType();
  std::cout << "\ninputs:";
  if (metaGraph->inputIndex() != nullptr) {
    std::cout << "#" << metaGraph->inputIndex()->size() << "\n";
    for (int i = 0; i < metaGraph->inputIndex()->size(); i++) {
      std::cout << " " << metaGraph->inputIndex()->Get(i);
    }
  } else {
    std::cout << " No inputs\n";
  }
  std::cout << "\noutputs:";
  if (metaGraph->outputIndex()) {
    std::cout << "#" << metaGraph->outputIndex()->size() << "\n";
    for (int i = 0; i < metaGraph->outputIndex()->size(); i++) {
      std::cout << " " << metaGraph->outputIndex()->Get(i);
    }
  };
  std::cout << "\n";
  std::cout << "print nodes \n====================\n";
  for (int i = 0; i < metaGraph->nodes()->size(); i++) {
    std::cout << "node #" << i << std::endl;
    auto node = metaGraph->nodes()->Get(i);
    printNode(node);
    std::cout << std::endl;
  }
  std::cout << "print tensors \n==================\n";
  for (int i = 0; i < metaGraph->allTensors()->size(); i++) {
    auto tensor = metaGraph->allTensors()->Get(i);
    std::cout << "tensor #" << i << "\n=============\n";
    printTensor(tensor);
  }
  std::cout << "print subgraphs \n==================\n";
  for (int i = 0; i < metaGraph->subGraph()->size(); i++) {
    auto subgraph = metaGraph->subGraph()->Get(i);
    std::cout << "subgraph #" << i << "\n=============\n";
    printSubGraph(subgraph);
  }

  auto g = Graph(metaGraph);
  std::vector<const CNode *> nodes;
  for (int i = 0; i < metaGraph->nodes()->size(); i++) {
    nodes.push_back(metaGraph->nodes()->Get(i));
  }
  // g.TopologicalSortNodes1(&nodes);
  g.MemoryTest1(nodes, "memory.txt");
  std::fstream outs("graph.dot", std::ios::out);
  createDot(metaGraph, outs);
}
