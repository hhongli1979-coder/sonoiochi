#include <iostream>
#include <fstream>
#include <string>
#include <getopt.h>
#include <tuple>
#include <list>

// #include "build/mindspore/proto/anf_ir.pb.h"
#include "build/proto/onnx.pb.h"

using namespace google::protobuf;

#define FLAG_TENSORS 0x01
#define FLAG_INPUT 0x02
#define FLAG_OUTPUT 0x04
#define FLAG_NODES 0x08
#define FLAG_SIMPLE 0x10
#define FLAG_DOT 0x20

enum type { etensor, enode, einput };
const std::vector<std::string> invalid_ops = {"Depend", "tuple_getitem", "make_tuple"};

void printType(onnx::TypeProto const &type) {
  if (type.has_tensor_type()) {
    onnx::TypeProto_Tensor const &t = type.tensor_type();
    if (t.has_elem_type()) std::cout << "type: " << t.elem_type() << "\n";
    if (t.has_shape()) {
      std::cout << "shape:";
      onnx::TensorShapeProto const &shape = t.shape();
      for (int i = 0; i < shape.dim_size(); i++) {
        if (shape.dim(i).has_dim_value())
          std::cout << shape.dim(i).dim_value() << " ";
        else if (shape.dim(i).has_dim_param())
          std::cout << shape.dim(i).dim_param() << " ";
      }
      std::cout << "\n";
    }
  } else {
    std::cout << "* no type\n";
  }
}

void printTensor(onnx::TensorProto const &tensor) {
  union {
    float x;
    unsigned char b[4];
  } val;

  std::cout << tensor.name();
  std::cout << " "
            << "t:" << tensor.data_type() << " ";
  if (tensor.has_raw_data()) {
    std::cout << "(" << tensor.raw_data().size() << ")\n";

    // const char* tmp =  (tensor.raw_data()).c_str();
    // for(int i=0; i < 1; i++){
    //   for(int j=0; j < sizeof(float); j++) {
    //     val.b[j] =tmp[j + sizeof(float)*i];
    //   }
    //   std::cout << val.x  << " ";
    // }
    // std::cout << std::endl;
  } else {
    switch (tensor.data_type()) {
      case onnx::TensorProto_DataType_FLOAT:
        std::cout << "[" << tensor.float_data_size() << "] {";
        for (int i = 0; i < tensor.float_data_size(); i++) {
          std::cout << tensor.float_data(i) << " ";
        }
        std::cout << "}\n";
        break;
      case onnx::TensorProto_DataType_BOOL:
      case onnx::TensorProto_DataType_INT32:
        std::cout << "[" << tensor.int32_data_size() << "] {";
        for (int i = 0; i < tensor.int32_data_size(); i++) std::cout << tensor.int32_data(i) << " ";
        std::cout << "}\n";
        break;
      case onnx::TensorProto_DataType_STRING:
        std::cout << "[" << tensor.string_data_size() << "] {";
        for (int i = 0; i < tensor.string_data_size(); i++) std::cout << tensor.string_data(i) << " ";
        std::cout << "}\n";
        break;
      default:
        std::cout << "\n";
    }
  }
  if (tensor.dims_size() > 0) std::cout << "dims\n";
  for (int i = 0; i < tensor.dims_size(); i++) std::cout << " " << tensor.dims(i);
  if (tensor.dims_size() > 0) std::cout << "\n";
}

void printValue(onnx::ValueInfoProto const &val) {
  if (val.has_name()) {
    std::cout << val.name() << "\n";
  } else {
    std::cout << "*noname\n";
  }

  if (val.has_type()) {
    printType(val.type());
  } else {
    std::cout << "*notype\n";
  }

  if (val.has_doc_string()) {
    std::cout << val.doc_string() << "\n";
  } else {
    std::cout << "nodocstring\n";
  }
}

void printNode(int idx, onnx::NodeProto const &node) {
  std::cout << "node " << idx << "\n=========================\n";
  std::cout << "name:" << node.name() << " op:" << node.op_type() << "\n";
  std::cout << "print node inputs (" << node.input_size() << ")\n";
  for (int i = 0; i < node.input_size(); i++) std::cout << node.input(i) << " ";
  std::cout << "\n";
  std::cout << "print node outputs (" << node.output_size() << ")\n";
  for (int i = 0; i < node.output_size(); i++) std::cout << node.output(i) << " ";
  std::cout << "\n";
  std::cout << "print node attributes (" << node.attribute_size() << ")\n";
  for (int i = 0; i < node.attribute_size(); i++) {
    onnx::AttributeProto const &attr = node.attribute(i);
    std::cout << i << ":" << attr.name() << " "
              << "( " << attr.ref_attr_name() << " ) " << attr.type() << "\n";
    switch (attr.type()) {
      case onnx::AttributeProto_AttributeType_TENSOR:
        if (attr.has_t()) {
          printTensor(attr.t());
        } else {
          std::cout << "no tensor\n";
        }
        break;
      case onnx::AttributeProto_AttributeType_TENSORS:
        std::cout << "# tensors:" << attr.tensors_size() << "\n";
        for (int i = 0; i < attr.tensors_size(); i++) printTensor(attr.tensors(i));
        break;
      case onnx::AttributeProto_AttributeType_UNDEFINED:
        std::cout << "undefined attribute type\n";
        break;
      default:
        std::cout << "un supported attribute type: " << attr.type() << "\n";
    }
  }
}

std::string trim(std::string name) {
  size_t pos = name.find_last_of("_.");
  if ((pos != string::npos) && (pos != 0)) pos = name.find_last_of("_.", pos - 1);
  if (pos != string::npos)
    return name.substr(pos + 1, string::npos);
  else
    return name;
}

std::string getNodeName(onnx::NodeProto const &node) {
  string name = node.name();
  if (name == "") name = node.output(0);
  return name;
}

bool is_input(const onnx::NodeProto &node, int nid, const std::map<std::string, std::tuple<int, type>> &map) {
  for (int i = 0; i < node.input_size(); i++) {
    auto it = map.find(node.input(i));
    if (it != map.end()) {
      int id;
      type t;
      std::tie(id, t) = it->second;
      if (t == enode) {
        if (id == nid) return true;
      }
    }
  }
  return false;
}

bool is_removed(onnx::NodeProto const &node) {
  if (std::find(invalid_ops.begin(), invalid_ops.end(), node.op_type()) != invalid_ops.end()) return true;
  return false;
}

std::list<std::tuple<int, type>> getParents(const onnx::GraphProto &graph, int id,
                                            const std::map<std::string, std::tuple<int, type>> &map) {
  std::list<std::tuple<int, type>> res;
  const onnx::NodeProto &node = graph.node(id);
  for (int i = 0; i < node.input_size(); i++) {
    auto it = map.find(node.input(i));
    if (it != map.end()) {
      int nid;
      type t;
      std::tie(nid, t) = it->second;
      if (t == enode) {
        const onnx::NodeProto &pnode = graph.node(nid);
        if (!is_removed(pnode)) {
          // depend only transfer 1:1 node
          bool found = false;
          if (node.op_type() == "Depend") {
            for (int j = 0; j < graph.node_size(); j++) {
              const onnx::NodeProto &cnode = graph.node(j);
              if ((j != id) && is_input(cnode, nid, map)) {
                found = true;
                break;
              }
            }
          }
          if (!found) res.push_back(it->second);
        } else {
          auto ls = getParents(graph, nid, map);
          if (ls.size() != 0) res.splice(res.end(), ls);
        }
      } else {
        res.push_back(it->second);
      }
    }
  }
  return res;
}

void createDot(onnx::GraphProto const &graph, std::fstream &outs, int flags) {
  std::map<std::string, std::tuple<int, type>> map;

  outs << "digraph " << '"' << graph.name() << '"' << "{\n";
  for (int i = 0; i < graph.initializer_size(); i++) {
    const onnx::TensorProto &tensor = graph.initializer(i);
    map[tensor.name()] = std::make_tuple(i, etensor);
    outs << '"' << tensor.name() << '"' << "[label=" << '"' << trim(tensor.name()) << '"' << " shape=box]\n";
  }

  for (int i = 0; i < graph.node_size(); i++) {
    const onnx::NodeProto &node = graph.node(i);
    if (((flags & FLAG_SIMPLE) == 0) || (!is_removed(node))) {
      outs << '"' << getNodeName(node) << '"' << "[label=" << '"' << node.op_type() << '"' << "]\n";
    }
    for (int j = 0; j < node.output_size(); j++) {
      map[node.output(j)] = std::make_tuple(i, enode);
    }
  }
  for (int i = 0; i < graph.input_size(); i++) {
    const onnx::ValueInfoProto &val = graph.input(i);
    if (map.find(val.name()) == map.end()) {
      map[val.name()] = std::make_tuple(i, einput);
      outs << '"' << val.name() << '"' << "[label=" << '"' << trim(val.name()) << '"' << "shape=box]\n";
    }
  }

  for (int i = 0; i < graph.node_size(); i++) {
    const onnx::NodeProto &node = graph.node(i);
    std::list<std::tuple<int, type>> res;
    if (flags & FLAG_SIMPLE) {
      if (is_removed(node))
        continue;
      else
        res = getParents(graph, i, map);
    } else {
      for (int j = 0; j < node.input_size(); j++) {
        auto it = map.find(node.input(j));
        if (it != map.end()) res.push_back(it->second);
      }
    }
    for (auto item : res) {
      int id;
      type t;
      std::tie(id, t) = item;
      switch (t) {
        case etensor:
          outs << '"' << graph.initializer(id).name() << '"' << "->" << '"' << node.name() << "\"\n";
          break;
        case enode:
          outs << '"' << getNodeName(graph.node(id)) << '"' << "->" << '"' << getNodeName(node) << "\"\n";
          break;
        case einput:
          outs << '"' << graph.input(id).name() << '"' << "->" << '"' << node.name() << "\"\n";
          break;
      }
    }
  }
  outs << "}\n";
}

void printGraph(onnx::GraphProto const &graph, int flags) {
  if (graph.has_name()) std::cout << "name:" << graph.name() << "\n";
  if (flags & FLAG_TENSORS) {
    std::cout << "print Tensors (" << graph.initializer_size() << ")\n";
    std::cout << "============================= \n";
    for (int i = 0; i < graph.initializer_size(); i++) {
      printTensor(graph.initializer(i));
    }
  }
  if (flags & FLAG_INPUT) {
    std::cout << "print inputs (" << graph.input_size() << ")\n";
    std::cout << "============================= \n";
    for (int i = 0; i < graph.input_size(); i++) {
      printValue(graph.input(i));
    }
  }
  if (flags & FLAG_OUTPUT) {
    std::cout << "print output (" << graph.output_size() << ")\n";
    std::cout << "============================= \n";
    for (int i = 0; i < graph.output_size(); i++) {
      printValue(graph.output(i));
    }
  }
  if (flags & FLAG_NODES) {
    std::cout << "print nodes (" << graph.node_size() << ")\n";
    std::cout << "============================= \n";
    for (int i = 0; i < graph.node_size(); i++) {
      printNode(i, graph.node(i));
    }
  }
}

onnx::ModelProto ParseModel(const char *name) {
  // Read the existing address book.
  onnx::ModelProto model;
  std::fstream input(name, std::ios::in | std::ios::binary);
  if (!model.ParseFromIstream(&input)) {
    std::cout << "Failed to parse nodes." << std::endl;
  }
  return model;
}

int main(int argc, char *argv[]) {
  // printNodes(argv[1]);
  int show_flag = 0;
  int c;
  std::string dot_name;
  while ((c = getopt(argc, argv, "stiond:")) != -1) {
    switch (c) {
      case 't':
        show_flag |= FLAG_TENSORS;
        break;
      case 'i':
        show_flag |= FLAG_INPUT;
        break;
      case 'o':
        show_flag |= FLAG_OUTPUT;
        break;
      case 'n':
        show_flag |= FLAG_NODES;
        break;
      case 's':
        show_flag |= FLAG_SIMPLE;
        break;
      case 'd':
        show_flag |= FLAG_DOT;
        std::string fname(optarg);
        dot_name = fname;
        break;
    }
  }
  auto model = ParseModel(argv[optind]);
  if (show_flag & FLAG_DOT) {
    std::fstream outs(dot_name, std::ios::out);
    createDot(model.graph(), outs, show_flag);
  } else {
    if (show_flag == 0) show_flag = FLAG_TENSORS | FLAG_INPUT | FLAG_OUTPUT | FLAG_NODES;
    printGraph(model.graph(), show_flag);
  }
  return 0;
}
