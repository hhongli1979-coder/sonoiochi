#include <iostream>
#include <fstream>
#include <string>
#include <getopt.h>
#include <tuple>
#include <list>

// #include "build/mindspore/proto/anf_ir.pb.h"
#include "build/proto/mind_ir.pb.h"

using namespace google::protobuf;
using namespace mind_ir;

#define FLAG_TENSORS 0x01
#define FLAG_INPUT 0x02
#define FLAG_OUTPUT 0x04
#define FLAG_NODES 0x08
#define FLAG_SIMPLE 0x10
#define FLAG_DOT 0x20

enum type { etensor, enode, einput };
const std::vector<std::string> invalid_ops = {"Depend", "tuple_getitem", "make_tuple"};
std::vector<std::string> tensors;

std::string EnumTensorType(int type) {
  std::string label;
  switch (type) {
    case TensorProto_DataType_UNDEFINED:
      label = "undefined";
      break;
    case TensorProto_DataType_FLOAT:
      label = "float";
      break;
    case TensorProto_DataType_UINT8:
      label = "uint8";
      break;
    case TensorProto_DataType_INT8:
      label = "int8";
      break;
    case TensorProto_DataType_UINT16:
      label = "uint16";
      break;
    case TensorProto_DataType_INT16:
      label = "int16";
      break;
    case TensorProto_DataType_INT32:
      label = "int32";
      break;
    case TensorProto_DataType_INT64:
      label = "int64";
      break;
    case TensorProto_DataType_STRING:
      label = "string";
      break;
    case TensorProto_DataType_BOOL:
      label = "bool";
      break;
    case TensorProto_DataType_FLOAT16:
      label = "float16";
      break;
    case TensorProto_DataType_DOUBLE:
      label = "double";
      break;
    case TensorProto_DataType_UINT32:
      label = "uint32";
      break;
    case TensorProto_DataType_UINT64:
      label = "uint64";
      break;
    case TensorProto_DataType_COMPLEX64:
      label = "complex64";
      break;
    case TensorProto_DataType_COMPLEX128:
      label = "complex128";
      break;
    case TensorProto_DataType_BFLOAT16:
      label = "bfloat16";
      break;
    case TensorProto_DataType_FLOAT64:
      label = "float64";
      break;
    default:
      label = "unknown";
      break;
  }
  return label;
}
std::string EnumAttributeType(int type) {
  std::string label;
  switch (type) {
    case AttributeProto_AttributeType_UNDEFINED:
      label = "undefined";
      break;
    case AttributeProto_AttributeType_FLOAT:
      label = "float";
      break;
    case AttributeProto_AttributeType_UINT8:
      label = "uint8";
      break;
    case AttributeProto_AttributeType_INT8:
      label = "int8";
      break;
    case AttributeProto_AttributeType_UINT16:
      label = "uint16";
      break;
    case AttributeProto_AttributeType_INT16:
      label = "int16";
      break;
    case AttributeProto_AttributeType_INT32:
      label = "int32";
      break;
    case AttributeProto_AttributeType_INT64:
      label = "int64";
      break;
    case AttributeProto_AttributeType_STRING:
      label = "string";
      break;
    case AttributeProto_AttributeType_BOOL:
      label = "bool";
      break;
    case AttributeProto_AttributeType_FLOAT16:
      label = "float16";
      break;
    case AttributeProto_AttributeType_DOUBLE:
      label = "double";
      break;
    case AttributeProto_AttributeType_UINT32:
      label = "uint32";
      break;
    case AttributeProto_AttributeType_UINT64:
      label = "uint64";
      break;
    case AttributeProto_AttributeType_COMPLEX64:
      label = "complex64";
      break;
    case AttributeProto_AttributeType_COMPLEX128:
      label = "complex128";
      break;
    case AttributeProto_AttributeType_BFLOAT16:
      label = "bfloat16";
      break;
    case AttributeProto_AttributeType_TENSOR:
      label = "tensor";
      break;
    case AttributeProto_AttributeType_GRAPH:
      label = "graph";
      break;
    case AttributeProto_AttributeType_TENSORS:
      label = "tensors";
      break;
    default:
      label = "unknown";
      break;
  }

  return label;
}

float GetFloatSum(const float *data, int size) {
  float sum = 0;
  for (int i = 0; i < size; i++) {
    sum += data[i];
  }
  return sum;
}

void printTensor(int id, TensorProto const &tensor, int limit = 0) {
  std::cout << id << ")" << tensor.name();
  std::cout << " "
            << "t:" << EnumTensorType(tensor.data_type()) << "";
  if (tensor.has_raw_data()) {
    const char *data = tensor.raw_data().data();

    std::cout << "(" << tensor.raw_data().size() << ")\n";
    if (tensor.data_type() == TensorProto_DataType_FLOAT) {
      const float *float_data = reinterpret_cast<const float *>(data);
      size_t size = tensor.raw_data().size() / sizeof(float);
      for (size_t i = 0; i < std::min(size, static_cast<size_t>(limit)); i++) {
        std::cout << float_data[i] << " ";
      }
      std::cout << "\nsum:" << GetFloatSum(float_data, size) << "\n";
    }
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
      case TensorProto_DataType_FLOAT:
        std::cout << "[" << tensor.float_data_size() << "] {";
        for (int i = 0; i < std::min(tensor.float_data_size(), limit); i++) {
          std::cout << tensor.float_data(i) << " ";
        }
        std::cout << "}\n";
        break;
      case TensorProto_DataType_BOOL:
      case TensorProto_DataType_INT32:
        std::cout << "[" << tensor.int32_data_size() << "] {";
        for (int i = 0; i < std::min(tensor.int32_data_size(), limit); i++) std::cout << tensor.int32_data(i) << " ";
        std::cout << "}\n";
        break;
      case TensorProto_DataType_INT64:
        std::cout << "[" << tensor.int64_data_size() << "] {";
        for (int i = 0; i < std::min(tensor.int64_data_size(), limit); i++) std::cout << tensor.int64_data(i) << " ";
        std::cout << "}\n";
        break;
      case TensorProto_DataType_STRING:
        std::cout << "[" << tensor.string_data_size() << "] {";
        for (int i = 0; i < std::min(tensor.string_data_size(), limit); i++) std::cout << tensor.string_data(i) << " ";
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

void printValue(ValueInfoProto const &val) {
  if (val.has_name()) {
    std::cout << val.name() << "\n";
  } else {
    std::cout << "*noname\n";
  }

  if (val.has_doc_string()) {
    std::cout << val.doc_string() << "\n";
  } else {
    std::cout << "nodocstring\n";
  }
}

void printNode(int idx, NodeProto const &node) {
  std::cout << "node " << idx << "\n=========================\n";
  std::cout << "name:" << node.name() << " op:" << node.op_type() << "\n";
  std::cout << "print node inputs (" << node.input_size() << ")\n";
  for (int i = 0; i < node.input_size(); i++) std::cout << node.input(i) << "\n";
  std::cout << "\n";
  std::cout << "print node outputs (" << node.output_size() << ")\n";
  for (int i = 0; i < node.output_size(); i++) std::cout << node.output(i) << "\n";
  std::cout << "\n";
  std::cout << "print node attributes (" << node.attribute_size() << ")\n";
  for (int i = 0; i < node.attribute_size(); i++) {
    AttributeProto const &attr = node.attribute(i);
    std::cout << i << ":" << attr.name() << " "
              << "( " << attr.ref_attr_name() << ":" << EnumAttributeType(attr.type()) << " ) [";
    switch (attr.type()) {
      case AttributeProto_AttributeType_TENSOR:
        if (attr.has_t()) {
          printTensor(i, attr.t());
        } else {
          std::cout << "no tensor";
        }
        break;
      case AttributeProto_AttributeType_UINT64:
      case AttributeProto_AttributeType_INT64:
        if (attr.ints_size() == 0) {
          std::cout << attr.i() << " ";
        } else {
          for (int i = 0; i < attr.ints_size(); i++) {
            std::cout << attr.ints(i) << " ";
          }
        }
        break;
      case AttributeProto_AttributeType_TENSORS:
        std::cout << "\n# tensors:" << attr.tensors_size() << "\n";
        for (int i = 0; i < attr.tensors_size(); i++) printTensor(i, attr.tensors(i));
        break;
      case AttributeProto_AttributeType_STRING:
        if (attr.strings_size() == 0) {
          std::cout << attr.s() << " ";
        } else {
          for (int i = 0; i < attr.strings_size(); i++) std::cout << attr.strings(i) << " ";
        }
        break;
      case AttributeProto_AttributeType_BOOL:
        std::cout << attr.i() << " ";
        break;
      case AttributeProto_AttributeType_FLOAT:
        if (attr.floats_size() == 0) {
          std::cout << attr.f() << "";
        } else {
          for (int i = 0; i < attr.floats_size(); i++) {
            std::cout << attr.floats(i) << " ";
          }
        }
        break;
      case AttributeProto_AttributeType_UNDEFINED:
        std::cout << "undefined";
        break;
      default:
        std::cout << "unsupported:" << attr.type();
    }
    std::cout << "]\n";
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

std::string trim_tensor(std::string name) {
  size_t pos = name.find_last_of('.');
  if (pos != string::npos)
    return name.substr(pos + 1, string::npos);
  else
    return name;
}

std::string getNodeName(NodeProto const &node) {
  string name = node.name();
  if (name == "") name = node.output(0);
  return name;
}

bool is_input(const NodeProto &node, int nid, const std::map<std::string, std::tuple<int, type>> &map) {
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

bool is_removed(NodeProto const &node) {
  if (std::find(invalid_ops.begin(), invalid_ops.end(), node.op_type()) != invalid_ops.end()) return true;
  return false;
}

std::list<std::tuple<int, type>> getParents(const GraphProto &graph, int id,
                                            const std::map<std::string, std::tuple<int, type>> &map) {
  std::list<std::tuple<int, type>> res;
  const NodeProto &node = graph.node(id);
  for (int i = 0; i < node.input_size(); i++) {
    auto it = map.find(node.input(i));
    if (it != map.end()) {
      int nid;
      type t;
      std::tie(nid, t) = it->second;
      if (t == enode) {
        const NodeProto &pnode = graph.node(nid);
        if (!is_removed(pnode)) {
          // depend only transfer 1:1 node
          bool found = false;
          if (node.op_type() == "Depend") {
            for (int j = 0; j < graph.node_size(); j++) {
              const NodeProto &cnode = graph.node(j);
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
bool IsOutNode(const GraphProto &graph, const NodeProto &node) {
  for (int i = 0; i < graph.output_size(); i++) {
    const ValueInfoProto &v = graph.output(i);
    if (v.has_name()) {
      for (int j = 0; j < node.output_size(); j++)
        if (v.name() == node.output(j)) {
          return true;
        }
    }
  }
  return false;
}

void createDot(GraphProto const &graph, std::fstream &outs, int flags) {
  std::map<std::string, std::tuple<int, type>> map;

  outs << "digraph " << '"' << graph.name() << '"' << "{\n";
  /*  for (int i = 0; i < graph.initializer_size(); i++) {
     const TensorProto &tensor = graph.initializer(i);
     map[tensor.name()] = std::make_tuple(i, etensor);
     outs << '"' << tensor.name() << '"' << "[label=" << '"' << trim(tensor.name()) << '"' << " shape=box]\n";
   }
  */
  std::string mark_output = "";
  for (int i = 0; i < graph.node_size(); i++) {
    const NodeProto &node = graph.node(i);
    if (IsOutNode(graph, node)) mark_output = "style=filled fillcolor=green";
    for (int j = 0; j < node.output_size(); j++) {
      map[node.output(j)] = std::make_tuple(i, enode);
    }
    if (((flags & FLAG_SIMPLE) == 0) || (!is_removed(node))) {
      outs << '"' << getNodeName(node) << '"' << "[label=" << '"' << node.op_type() << '"' << " "
           << " " << mark_output << "]\n";
    }
  }

  for (int i = 0; i < graph.node_size(); i++) {
    const NodeProto &node = graph.node(i);
    if (((flags & FLAG_SIMPLE) == 0) || (!is_removed(node))) {
      outs << '"' << getNodeName(node) << '"' << "[label=" << '"' << node.op_type() << '"' << "]\n";
    }
    for (int j = 0; j < node.output_size(); j++) {
      map[node.output(j)] = std::make_tuple(i, enode);
    }
  }

  for (int i = 0; i < graph.input_size(); i++) {
    const ValueInfoProto &val = graph.input(i);
    if (map.find(val.name()) == map.end()) {
      map[val.name()] = std::make_tuple(i, einput);
      outs << '"' << val.name() << '"' << "[label=" << '"' << trim(val.name()) << '"' << "shape=box]\n";
    }
  }

  // find all inputs that are not mapped
  for (int i = 0; i < graph.node_size(); i++) {
    const NodeProto &node = graph.node(i);
    for (int j = 0; j < node.input_size(); j++) {
      if (map.find(node.input(j)) == map.end()) {
        outs << '"' << node.input(j) << '"' << "[label=" << '"' << trim_tensor(node.input(j)) << '"'
             << "shape=folder]\n";
        tensors.push_back(node.input(j));
        map[node.input(j)] = std::make_tuple(tensors.size() - 1, etensor);
      }
    }
  }

  for (int i = 0; i < graph.node_size(); i++) {
    const NodeProto &node = graph.node(i);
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
        case enode:
          outs << '"' << getNodeName(graph.node(id)) << '"' << "->" << '"' << getNodeName(node) << "\"\n";
          break;
        case einput:
          outs << '"' << graph.input(id).name() << '"' << "->" << '"' << node.name() << "\"\n";
          break;
        case etensor:
          outs << '"' << tensors[id] << '"' << "->" << '"' << getNodeName(node) << "\"\n";
          break;
      }
    }
  }
  outs << "}\n";
}

void printGraph(GraphProto const &graph, int flags) {
  if (graph.has_name()) std::cout << "name:" << graph.name() << "\n";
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
  if (flags & FLAG_TENSORS) {
    std::cout << "print tensors (" << graph.parameter_size() << ")\n";
    std::cout << "============================= \n";
    for (int i = 0; i < graph.parameter_size(); i++) {
      printTensor(i, graph.parameter(i), 5);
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

ModelProto ParseModel(const char *name) {
  // Read the existing address book.
  ModelProto model;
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
