#include "frontend/parallel/auto_debug.h"

#include <sstream>
#include <fstream>

#include "include/common/debug/dump_proto.h"
#include "frontend/parallel/parameter_manager.h"

namespace mindspore {
namespace parallel {

bool enable_debug_prints() {
  static bool enabled = false;
  static bool init = false;

  if (!init) {
    char * enable_debug_print_str = std::getenv("PL_ENABLE_DEBUG_PRINTS");
    if (enable_debug_print_str != nullptr && std::string(enable_debug_print_str) == "1") {
      enabled = true;
    }

    init = true;
  }

  return enabled;
}

void DumpAllProto(const FuncGraphPtr & root, const std::string & base_path) {

    DumpIRProto(root, base_path + "_root");

    auto graphs = root->func_graphs_used_total();

    size_t i = 0;
    for (auto & graph : graphs) {
        DumpIRProto(graph, base_path + "_" + std::to_string(i++));
    }
}


std::string TensorToStr(const TensorStr4D & tensor)
{
  std::ostringstream oss;

  oss << "["
      << tensor.str_n << "," << tensor.str_c << "," << tensor.str_h << "," << tensor.str_w
      << "]";

  return oss.str();
}

std::string TensorToStr(const TensorStr4D * tensors, size_t n)
{
  std::ostringstream oss;

  oss << "{";

  for (size_t i_tensor = 0; i_tensor < n; ++i_tensor) {
    if (i_tensor > 0) {
      oss << ",";
    }

    oss << TensorToStr(tensors[i_tensor]);
  }

  oss << "}";

  return oss.str();
}

std::string StratToStr(const StrategyRec & str, size_t n_node_in) {
  std::ostringstream oss;

  oss << "in=" << TensorToStr(str.inputTensor, n_node_in) << " out=" << TensorToStr(str.outputTensor)
      << " cut=" << str.cut_counter;
  
  return oss.str();
}

std::string NodeToStr(const Graph::NodeType & node) {
  //return StratToStr(node.apply.str, node.node_in.size());
  return StratToStr(node.apply.str, 3);
}

std::string PrintStrat(const StrategyRec & str, size_t input_num)
{
  std::ostringstream oss;

  oss << "in=" << TensorToStr(str.inputTensor, input_num) << " out=" << TensorToStr(str.outputTensor)
      << " cut=" << str.cut_counter;
  
  return oss.str();
}

std::string DimsToStr(const Dimensions & dims) {
  std::ostringstream oss;

  oss << "[";
  for (size_t j = 0; j < dims.size(); ++j) {
    oss << dims[j];
    if (j != dims.size() - 1) {
      oss << ",";
    }
  }
  oss << "]";

  return oss.str();
}

std::string StraToStr(const Strategy & stra) {
  std::ostringstream oss;

  if (stra.GetInputNumber() > 0) {
    for (size_t i = 0; i < stra.GetInputNumber(); ++i) {
      oss << DimsToStr(stra.GetInputDim()[i]);
      if (i != stra.GetInputNumber() - 1) {
        oss << ",";
      }
    }
  }
  else {
    oss << "[empty]";
  }

  return oss.str();
}

std::string ShapeToStr(const Shape & shape) {
  std::ostringstream oss;

  oss << "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    oss << shape[i];
    if (i != shape.size() - 1) {
      oss << ",";
    }
  }
  oss << ")";

  return oss.str();
}


std::string Shape4DToStr(const Shape4D & shape) {
  std::ostringstream oss;

  oss << "(";
  if (shape.shape_n > 1)
    oss << shape.shape_n << ",";
  if (shape.shape_c > 1)
    oss << shape.shape_c << ",";
  if (shape.shape_h > 1)
    oss << shape.shape_h << ",";
  if (shape.shape_w > 1)
    oss << shape.shape_w;
  oss << ")";

  return oss.str();
}


std::string Strat4DToStr(const TensorParam & t) {
  std::ostringstream oss;

  oss << "[";
  if (t.tensor_shape.shape_n > 1)
    oss << (int)(1/t.tensor_str.str_n) << ",";
  if (t.tensor_shape.shape_c > 1)
    oss << (int)(1/t.tensor_str.str_c) << ",";
  if (t.tensor_shape.shape_h > 1)
    oss << (int)(1/t.tensor_str.str_h) << ",";
  if (t.tensor_shape.shape_w > 1)
    oss << (int)(1/t.tensor_str.str_w);
  oss << "]";

  return oss.str();
}

std::string OpInputsToStr(const OperatorInfoPtr & op) {
  if (op == nullptr) {
    return "(null)";
  }

  std::ostringstream oss;

  bool first = true;

  for (auto op_info : op->inputs_tensor_info()) {
    oss << ShapeToStr(op_info.shape());

    if (first) {
      oss << ",";
    }
    first = false;
  }

  return oss.str();
}

void PrintStrategies(const std::shared_ptr<Graph> &graph)
{
  MS_LOG(INFO) << "PrintStrategies";
  size_t n_node = graph->nodes.size();
  for (size_t i_node = 0; i_node < n_node; ++i_node) {
    std::cout << graph->nodes[i_node].name << ": {";
    for (size_t i_str = 0; i_str < graph->nodes[i_node].apply.strs.size(); ++i_str) {
      if (i_str > 0) {
        std::cout << ", ";
      }
      std::cout << StratToStr(graph->nodes[i_node].apply.strs[i_str], 3);
    }

    std::cout << "}" << std::endl;
  }
}

void PrintSelectedStrategy(const std::shared_ptr<Graph> &graph) {
  size_t n_node = graph->nodes.size();
  for (size_t i_node = 0; i_node < n_node; ++i_node) {
    MS_LOG(INFO) << "PrintSelectedStrategy"
                 << graph->nodes[i_node].name << " " << NodeToStr(graph->nodes[i_node]) 
               //<< " stage="
               //<< graph->nodes[i_node].pipeline_stage 
              << std::endl;
  }
}

std::string PrintStrategys(const Strategies & stra) {
  std::ostringstream oss;

  for (size_t i = 0; i < stra.size(); ++i) {
    oss << DimsToStr(stra[i]);
    if (i != stra.size() - 1) {
      oss << ",";
    }
  }

  return oss.str();
}

std::string AllStrasToStr(const std::vector<OperatorInfoPtr> & ops) {
  std::ostringstream oss;

  for (size_t i = 0; i < ops.size(); ++i) {
    oss << "i=" << i << "\t" << OperatorToStr(ops[i]) << std::endl;
  }

  oss << "\n\n\n" << std::endl;

  return oss.str();
}

void PrintAllStras(const std::vector<OperatorInfoPtr> & ops) {
  MS_LOG(INFO) << AllStrasToStr(ops) << std::endl;
}

void DumpAllStras(const std::vector<OperatorInfoPtr> & ops, const std::string & path) {
  std::string path_graph = GetSaveGraphsPathName(path);
  std::ofstream os(path_graph);

  os << AllStrasToStr(ops) << std::endl;

  os.close();
}

std::string OperatorToStr(const OperatorInfoPtr &op) {
  std::ostringstream oss;

  oss << op->name() << " " << OpInputsToStr(op) << " " << (op->selected_strategy() ? StraToStr(*op->selected_strategy()) : "[null]");

  return oss.str();
}

// WriteCostGraph_1 Following three functions
std::string CostGraphToStr() {
  std::ostringstream oss;
  auto ops = entire_costgraph->GetOperators();
  for (size_t i = 0; i < ops.size(); ++i) {
    oss << "i=" << i << "\tname=" << ops[i]->name() << std::endl;
    oss << "Prev (" << ops[i]->prev_edges().size() << ") :" << std::endl;
    for (size_t i_prev_edge = 0; i_prev_edge < ops[i]->prev_edges().size(); ++i_prev_edge) {
      oss << "\t" << ops[i]->prev_edges()[i_prev_edge]->edge_name() << std::endl;
    }
    oss << "Succ (" << ops[i]->succ_edges().size() << ") :" << std::endl;
    for (size_t i_succ_edge = 0; i_succ_edge < ops[i]->succ_edges().size(); ++i_succ_edge) {
      oss << "\t" << ops[i]->succ_edges()[i_succ_edge]->edge_name() << std::endl;
    }
  }

  return oss.str();
}

void PrintCostGraph() {  MS_LOG(INFO) << CostGraphToStr(); }
void PrintCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops) {

  for (size_t iter_ops = 0; iter_ops < ops.size(); iter_ops++) {
    MS_LOG(INFO) << OperatorWithEdgesToStr(ops, iter_ops);
  }
}

void WriteCostGraph(const std::string &path = "costgraph") {
  static size_t i_graph = 0;
  std::ofstream os(path + std::to_string(i_graph++));

  os << CostGraphToStr();

  os.close();
}

// WriteCostGraph_2 Following three functions
std::string OperatorWithEdgesToStr(const OperatorInfoPtr &op) {
  std::ostringstream oss;

  oss << OperatorToStr(op) << std::endl;
  
  oss << "Prev (" << op->prev_edges().size() <<  ") :" << std::endl;
  for (size_t i_prev_edge = 0; i_prev_edge < op->prev_edges().size(); ++i_prev_edge) {
    oss << "\t" << OperatorToStr(op->prev_edges()[i_prev_edge]->prev_operator()) << "\n";
  }
  oss << "Succ (" << op->succ_edges().size() <<  ") :" << std::endl;
  for (size_t i_succ_edge = 0; i_succ_edge < op->succ_edges().size(); ++i_succ_edge) {
    oss << "\t" << OperatorToStr(op->succ_edges()[i_succ_edge]->next_operator()) << "\n";
  }

  return oss.str();
}

std::string OperatorWithEdgesToStr(const std::vector<std::shared_ptr<OperatorInfo>> &ops, size_t i_ops) {
  std::ostringstream oss;

  oss << "i=" << i_ops << "\t" << OperatorWithEdgesToStr(ops[i_ops]);

  return oss.str();
}

void WriteCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops, const std::string & path) {
  std::string path_graph = GetSaveGraphsPathName(path);
  std::ofstream os(path_graph);

  for (size_t iter_ops = 0; iter_ops < ops.size(); iter_ops++) {
    os << OperatorWithEdgesToStr(ops, iter_ops);
  }

  os.close();
}

void WriteDotParameters(std::ofstream & os,
                        const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                        const FuncGraphPtr &root,
                        const std::vector<std::vector<std::string>> &input_tensor_names) {
  auto param_users = GetParameterUsers(root, input_tensor_names);
  for (auto & user_pair : param_users) {
    std::string param_id = user_pair.first;
    std::replace(param_id.begin(), param_id.end(), '.', '_');

    os << " " << param_id << " ["
      << "style=filled fontcolor=white fillcolor=black shape=box"
      << "]"
      << std::endl;

    for (auto & user : user_pair.second) {
      os << param_id << " -> " << ops[user]->name() << std::endl;
    }
  }
}

void WriteDotNodes(std::ofstream & os,
                   const std::vector<std::shared_ptr<OperatorInfo>> &ops) {
  for (size_t iter_ops = 0; iter_ops < ops.size(); iter_ops++) {
    std::string style_str = "style=filled fontcolor=white ";
    if (IsMainOperator(iter_ops)) {
      style_str += "fillcolor=red";
    }
    else {
      style_str += "fillcolor=blue";
    }

    os << "  " << ops[iter_ops]->name() << " ["
       << "label=\"" << ops[iter_ops]->name() << "\\n"
                     << OpInputsToStr(ops[iter_ops]) << "\\n"
                     << (ops[iter_ops]->selected_strategy() ? StraToStr(*ops[iter_ops]->selected_strategy()) : "[null]")
       << "\""
       << " " << style_str
       << "]" << std::endl;
  }
}

void WriteDotEdges(std::ofstream & os,
                   const std::vector<std::shared_ptr<OperatorInfo>> &ops) {
  for (size_t iter_ops = 0; iter_ops < ops.size(); iter_ops++) {
    for (size_t i_prev_edge = 0; i_prev_edge < ops[iter_ops]->prev_edges().size(); ++i_prev_edge) {
      os << "  " << ops[iter_ops]->prev_edges()[i_prev_edge]->prev_operator()->name() << " -> " << ops[iter_ops]->name() 
         << "[headlabel=\"" << i_prev_edge << "\"]"
      << std::endl;
    }
  }
}

void WriteDotProps(std::ofstream & os,
                   const std::vector<std::shared_ptr<OperatorInfo>> &ops) {
  auto & propagations = GetPropagations();

  std::map<propagation_mode, std::string> mode_color;
  mode_color[propagation_mode::forward] = "blue";
  mode_color[propagation_mode::backward] = "red";
  mode_color[propagation_mode::shared_param] = "yellow";

  for (size_t i = 0; i < propagations.size(); ++i) {
    auto color = mode_color[propagations[i].type];
    os << ops[propagations[i].src]->name() << " -> " << ops[propagations[i].dst]->name()
    << " [color=" << color << " fontcolor=" << color
    << " xlabel=\"#" << std::to_string(i) << " " << propagations[i].note << "\""
    << " constraint=false"
    << "]"
    << std::endl;
  }
}

void OpenDotGraph(std::ofstream & os) {
  os << "digraph G {" << std::endl
     << "  ranksep=.75;" << std::endl
     << "  graph["
     << "rankdir=LR "
     << "splines=ortho"
     << "]" << std::endl;
}


void CloseDotGraph(std::ofstream & os) {
  os << "}" << std::endl;
}

void WriteDotCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                       const std::string & path) {

  std::string path_graph = GetSaveGraphsPathName(path);
  std::ofstream os(path_graph);

  OpenDotGraph(os);

  WriteDotNodes(os, ops);
  WriteDotEdges(os, ops);
  WriteDotProps(os, ops);

  CloseDotGraph(os);

  os.close();
}

void WriteDotCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                       const FuncGraphPtr &root,
                       const std::vector<std::vector<std::string>> &input_tensor_names,
                       const std::string & path) {

  std::string path_graph = GetSaveGraphsPathName(path);

  std::ofstream os(path_graph);

  OpenDotGraph(os);

  WriteDotNodes(os, ops);
  WriteDotEdges(os, ops);
  WriteDotProps(os, ops);

  WriteDotParameters(os, ops, root, input_tensor_names);

  CloseDotGraph(os);

  os.close();
}

void DumpPropagations(const std::string & path, const std::vector<std::shared_ptr<OperatorInfo>> &ops) {
  std::string path_graph = GetSaveGraphsPathName(path);
  std::ofstream os(path_graph);

  auto & propagations(GetPropagations());

  for (size_t i = 0; i < propagations.size(); ++i) {
    os << PropagationModeStr(propagations[i].type) << "\t" <<  OperatorToStr(ops[propagations[i].src]) << " -> " << OperatorToStr(ops[propagations[i].dst]) << " : " << propagations[i].note << std::endl;
  }

  os.close();
}

std::string PropagationModeStr(const propagation_mode mode) {
  static std::vector<std::string> mode_str {"other", "forward", "backward", "shared_param"};

  return mode_str[mode];
}


void RegisterPropagationLink(size_t src, size_t dst,
                             propagation_mode type,
                             const std::string & note) {  
  GetPropagations().push_back({src, dst, type, note});
}

void RegisterMainOperator(size_t i_op) {
  auto & main_ops = GetMainOperators();
  main_ops.push_back(i_op);
}

std::vector<propagation_t> & GetPropagations() {
  static std::vector<propagation_t> propagations;
  return propagations;
}

std::vector<size_t> & GetMainOperators() {
  static std::vector<size_t> main_ops;
  return main_ops;
}

bool IsMainOperator(size_t i_op) {
  auto & main_ops = GetMainOperators();
  return std::find(main_ops.begin(), main_ops.end(), i_op) != main_ops.end();
}

std::map<std::string, std::vector<size_t> > GetParameterUsers(const FuncGraphPtr &root, const std::vector<std::vector<std::string> > &input_tensor_names) {

  std::map<std::string, std::vector<size_t> > param_users;

  AnfNodePtr ret = root->get_return();
  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(ret);

  for (auto &node : all_nodes) {
    if (node->isa<Parameter>()) {
      ParameterUsersInfo parameter_users_info = FindParameterUsers(node, IsParallelCareNode, all_nodes);
      auto users_set = parameter_users_info.second.second;
      if (users_set.size() >= 1) {
        MS_LOG(INFO) << "Parameter " << parameter_users_info.first << " has " << users_set.size() << " users.";
        std::vector<std::string> param_users_uniqueid;
        for (auto user : users_set) {
          MS_LOG(INFO) << "with ID: " << user.first->UniqueId() << " and name: " << user.first->UniqueName();
          param_users_uniqueid.push_back(user.first->UniqueId());
        
          size_t user_index = SIZE_MAX;
          for (size_t i = 0; i < input_tensor_names.size(); i++) {
            if (input_tensor_names[i][0] == user.first->UniqueId()) {
              user_index = i;
            }
          }
          if (user_index != SIZE_MAX) {
            param_users[parameter_users_info.first].push_back(user_index);
          }
        }
      }
    }
  }
  return param_users;
}


void WriteDotRecGraph(const Graph &graph, const std::string & path) {

  std::string path_graph = GetSaveGraphsPathName(path);
  std::ofstream os(path_graph);

  MS_LOG(INFO) << "Write Rec Graph in Dot format in " << path_graph ;

  OpenDotGraph(os);

  for (size_t iter_ops = 0; iter_ops < graph.nodes.size(); iter_ops++) {
    os << "  " << iter_ops << " [" 
       << "label=\"" << graph.nodes[iter_ops].name << "(" << iter_ops << ")\\n"
                     << Shape4DToStr(graph.nodes[iter_ops].tensor_parm.tensor_shape) << "\\n"
                     << Strat4DToStr(graph.nodes[iter_ops].tensor_parm) << "\\n"
       << "\""
       << "]" << std::endl;
  }

  for (size_t iter_ops = 0; iter_ops < graph.nodes.size(); iter_ops++) {
    for (size_t i_prev_edge = 0; i_prev_edge < graph.nodes[iter_ops].node_in.size(); ++i_prev_edge) {
        os << "  " <<  graph.nodes[iter_ops].node_in[i_prev_edge] << " -> " << iter_ops << std::endl; 
    }
  }

  for (size_t iter_ops = 0; iter_ops < graph.nodes.size(); iter_ops++) {
    for (size_t i_prev_edge = 0; i_prev_edge < graph.nodes[iter_ops].node_in_aux.size(); ++i_prev_edge) {
        os << "  " <<  graph.nodes[iter_ops].node_in_aux[i_prev_edge] << " -> " << iter_ops << 
          "[constraint=false, style=dashed, color=grey]" << std::endl; 
    }
  }

  CloseDotGraph(os);

}

std::string RecGraphToStr(std::shared_ptr<Graph> graph) {
  std::ostringstream oss;

  for (auto node : graph->nodes) {
    oss << "[" << node.name << "]\n";
    oss << "inputs: ";
    for (auto in : node.node_in) {
      oss << graph->nodes[in].name << " ";
    }
    oss << "\noutputs: ";
    for (auto out : node.node_out) {
      oss << graph->nodes[out].name << " ";
    }
    oss << "\n";
  }

  return oss.str();
}

void DumpRecGraph(std::shared_ptr<Graph> graph, const std::string &path) {
  std::ofstream os(path);

  os << RecGraphToStr(graph) << std::endl;

  os.close();
}

void PrintRecGraph(std::shared_ptr<Graph> graph) { MS_LOG(INFO) << RecGraphToStr(graph); }

void CheckGroups(const std::vector<std::shared_ptr<OperatorInfo>> &ops) {
  std::vector<size_t> groups(ops.size());
  
  for(size_t i = 0; i < ops.size(); ++i) {
    groups[i] = i;
  }

  bool changes;
    
  do {
    changes = false;

    for(size_t i = 0; i < ops.size(); ++i) {
      for(auto & edge : ops[i]->prev_edges()) {
        auto other_op = edge->prev_operator();
        size_t other_index = OpNameToId(ops, other_op);

        if (groups[other_index] > groups[i]) {
          groups[other_index] = groups[i];
          changes = true;
        }
      }
      for(auto & edge : ops[i]->succ_edges()) {
        auto other_op = edge->next_operator();
        size_t other_index = OpNameToId(ops, other_op);

        if (groups[other_index] > groups[i]) {
          groups[other_index] = groups[i];
          changes = true;
        }
      }
    }
  } while (changes == true);

  std::map<size_t, std::vector<size_t> > group_map;
  for(size_t i = 0; i < ops.size(); ++i) {
    group_map[groups[i]].push_back(i);
  }
  for(auto it= group_map.begin(); it != group_map.end(); ++it) {
    std::cout << "Group " << it->first << " has " << it->second.size() << " operators" << std::endl;

    for (size_t iter_ops : it->second) {
      std::cout << OperatorWithEdgesToStr(ops, iter_ops);
    }
  }
}

size_t OpNameToId(const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                  const std::shared_ptr<OperatorInfo> & op) {
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i]->name() == op->name()) {
      return i;
    }
  }

  return SIZE_MAX;
}

void PrintRemaining(const std::shared_ptr<Graph> &graph,
                    const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                    const std::vector<std::vector<std::string>> &input_tensor_names,
                    const std::shared_ptr<std::vector<size_t>> &index_list,
                    const std::shared_ptr<std::vector<size_t>> &no_stra_op_list) {

  for (size_t iter_list = 0; iter_list < no_stra_op_list->size(); iter_list++) {
    auto iter_ops = no_stra_op_list->at(iter_list);

    std::cout << OperatorWithEdgesToStr(ops, iter_ops);

    //size_t in = FindIndexOfOperatorIncoming(ops, input_tensor_names, iter_ops);
    //std::cout << "incoming: " << ((in == SIZE_MAX) ? "Not found" : OperatorToStr(ops[in])) << std::endl;

    //size_t out = FindIndexOfOperatorOutgoing(ops, input_tensor_names, iter_ops);
    //std::cout << "outgoing: " << ((out == SIZE_MAX) ? "Not found" : OperatorToStr(ops[out])) << std::endl;

    //size_t outv2 = FindIndexOfOperatorOutgoingV2(ops, input_tensor_names, iter_ops);
    //std::cout << "outgoing(no stra required): " << ((outv2 == SIZE_MAX) ? "Not found" : OperatorToStr(ops[outv2])) << std::endl;
  }
}

// std::string CellGraphToString(PipelineCellGraph & cell_graph) {
//   std::ostringstream oss;

//   auto & cell_nodes = cell_graph.GetCells();
//   auto & cell_edges = cell_graph.GetEdges();

//   for (auto & node : cell_nodes) {
//     oss << node->ToString() << " (stage=" << node->stage() << ")" << std::endl;   
//   }

//   for (auto it = cell_edges.begin(); it != cell_edges.end(); ++it) {
//     oss << cell_nodes[it->first]->ToString() << " (stage=" << cell_nodes[it->first]->stage() << ")"
//         << " -> "
//         << cell_nodes[it->second]->ToString() << " (stage=" << cell_nodes[it->second]->stage() << ")"
//         << std::endl;
//   }

//   return oss.str();
// }

// void PrintCellGraph(PipelineCellGraph & cell_graph) {
//   std::cout << CellGraphToString(cell_graph) << std::endl;
// }

// void WriteCellGraph(const std::string & path, PipelineCellGraph & cell_graph) {
//   std::string path_graph = GetSaveGraphsPathName(path);
//   std::ofstream os(path_graph);

//   os << CellGraphToString(cell_graph) << std::endl;

//   os.close();
// }

// void WriteDotCellGraph(const std::string & path, PipelineCellGraph & cell_graph) {
//   std::string path_graph = GetSaveGraphsPathName(path);
//   std::ofstream os(path_graph);
  
//   auto & cell_nodes = cell_graph.GetCells();
//   auto & cell_edges = cell_graph.GetEdges();

//   os << "digraph G {" << std::endl
//      << "  ranksep=.75;" << std::endl
//      << "  graph["
//      << "dpi=50 "
//      << "rankdir=BT "
//      << "]" << std::endl;

//   for (size_t i = 0; i < cell_nodes.size(); ++i) {
//     std::string style_str = "style=filled fontcolor=white shape=rect ";
//     style_str += "fillcolor=dodgerblue2";

//     os << "  " << i << " ["
//        << "label=\"" << cell_nodes[i]->ToString() << "\\n"
//                      << "stage=" << cell_nodes[i]->stage()
//        << "\""
//        << " " << style_str
//        << "]" << std::endl;
//   }

//   for (auto edge : cell_edges) {
//     os << "  " << edge.first << " -> " << edge.second
//        << std::endl;
//   }

//   os << "}" << std::endl;

//   os.close();
// }

} // parallel
} // mindspore