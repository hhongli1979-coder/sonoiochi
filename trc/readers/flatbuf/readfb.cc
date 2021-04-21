#include <iostream>
#include <fstream>
#include <string>
#include <getopt.h>
#include <map>

#include "schema/model_generated.h"
#include "schema/ops_generated.h"
#include "core/ir/dtype/type_id.h"

using namespace mindspore::schema;

#define PRINT_ATTR(x, name) std::cout << #name << ": " << x->name() << "\n";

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

std::string tensor_name(const MetaGraph *graph, int index) { return graph->allTensors()->Get(index)->name()->str(); }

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
        outs << "\"" << tensor_name(graph, in) << "\" [shape=box label=\"" << in << "\\n"
             << fmt_str(graph, in) << "\"]\n";
        outs << "\"" << tensor_name(graph, in) << "\"";
      } else
        outs << "\"" << it->second << "\"";
      outs << "->\"" << node_name << "\" [label=\"" << in << "\"]\n";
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

void printNode(const CNode *node) {
  std::cout << "full name: " << node->name()->str() << "\n";
  std::cout << "primitive: " << EnumNamePrimitiveType(node->primitive()->value_type()) << "\n";
  std::cout << "inputs:\n";
  for (int i = 0; i < node->inputIndex()->size(); i++) {
    std::cout << " " << node->inputIndex()->Get(i);
    std::cout << "\n";
  }
  std::cout << "outputs:\n";
  for (int i = 0; i < node->outputIndex()->size(); i++) {
    std::cout << " " << node->outputIndex()->Get(i);
    std::cout << "\n";
  }
  if (node->primitive()->value_type() == PrimitiveType_Conv2DFusion)
    printConvAttr(node->primitive()->value_as_Conv2DFusion());
  // else if (node->primitive()->value_type() == PrimitiveType_Conv2DFusion)
  // printDWConv(node->primitive()->value_as_Conv2DFusion());
}

void printTensor(const Tensor *tensor) {
  union {
    float x;
    unsigned char b[4];
    int i;
  } val;

  std::cout << "tensor name: " << tensor->name()->str() << "\n";
  std::cout << "tensor type: " << TensorType(tensor->nodeType()) << "\n";
  std::cout << "format:" << fmt_str(tensor->format()) << "\n";
  std::cout << "data type:" << data_type_str(tensor->dataType()) << "\n";
  std::cout << "dim: ";
  auto dims = tensor->dims();
  if (dims != nullptr) {
    for (int i = 0; i < dims->size(); i++) {
      std::cout << " " << dims->Get(i);
    }
  }
  std::cout << "\n";
  int size = (tensor->data()) ? tensor->data()->size() : 0;
  int min = std::min(size / static_cast<int>(sizeof(float)), 5);
  std::cout << "size: " << size << std::endl;
    if (tensor->dataType() == mindspore::kNumberTypeFloat32) {
      const auto val = reinterpret_cast<const float *>(tensor->data()->data());
      for (int i = 0; i < min; i++) std::cout << val[i] << " ";
      std::cout << "\n";
    }
}

int main(int argc, char **argv) {
  if (argc < 2) std::cout << "please enter fb file \n";
  std::ifstream infile;
  infile.open(argv[1], std::ios::binary | std::ios::in);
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

  std::cout << "network : =========\n ";
  std::cout << "name :" << metaGraph->name() << "\n";
  std::cout << "format: " << metaGraph->fmkType() << "\n";
  std::cout << "inputs:";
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
  std::cout << "print nodes \n ====================\n";
  for (int i = 0; i < metaGraph->nodes()->size(); i++) {
    std::cout << "node #" << i << std::endl;
    auto node = metaGraph->nodes()->Get(i);
    printNode(node);
    std::cout << std::endl;
  }
  std::cout << "print tensors \n ==================\n";
  for (int i = 0; i < metaGraph->allTensors()->size(); i++) {
    auto tensor = metaGraph->allTensors()->Get(i);
    std::cout << "tensor #" << i << "\n=============\n";
    printTensor(tensor);
  }
  std::fstream outs("graph.dot", std::ios::out);
  createDot(metaGraph, outs);
}
