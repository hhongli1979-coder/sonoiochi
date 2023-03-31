#ifndef PARALLEL_AUTO_DEBUG_H_
#define PARALLEL_AUTO_DEBUG_H_

#include <string>

#include "ir/func_graph.h"

#include "ir/value.h"
#include "frontend/parallel/ops_info/operator_info.h"
#include "frontend/parallel/strategy.h"
#include "frontend/parallel/auto_parallel/edge_costmodel.h"
#include "frontend/parallel/auto_parallel/graph_costmodel.h"
#include "frontend/parallel/auto_parallel/rec_core/rec_graph.h"


namespace mindspore {
namespace parallel {

bool enable_debug_prints();

void DumpAllProto(const FuncGraphPtr & root, const std::string & base_path);

std::string TensorToStr(const TensorStr4D & tensor);
std::string TensorToStr(const TensorStr4D * tensors, size_t n);
std::string NodeToStr(const Graph::NodeType & node);
std::string PrintStrat(const StrategyRec & str, size_t input_num);
std::string DimsToStr(const Dimensions & dims);
std::string ShapeToStr(const Shape & shape);
std::string Shape4DToStr(const Shape4D & shape);
std::string OperatorToStr(const OperatorInfoPtr &op);

std::string StratToStr(const StrategyRec & str, size_t n_node_in);
std::string StraToStr(const Strategy & stra);
void PrintStrategies(const std::shared_ptr<Graph> &graph);
void PrintSelectedStrategy(const std::shared_ptr<Graph> &graph);
std::string PrintStrategys(const Strategies & stra);
std::string AllStrasToStr(const std::vector<OperatorInfoPtr> & ops);
void PrintAllStras(const std::vector<OperatorInfoPtr> & ops);
void DumpAllStras(const std::vector<OperatorInfoPtr> & ops, const std::string & path);


std::string CostGraphToStr();
void PrintCostGraph();
void PrintCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops);
void WriteCostGraph(const std::string &path);

std::string OperatorWithEdgesToStr(const OperatorInfoPtr &op);
std::string OperatorWithEdgesToStr(const std::vector<std::shared_ptr<OperatorInfo>> &ops, size_t i_ops);
std::map<std::string, std::vector<size_t> > GetParameterUsers(const FuncGraphPtr &root, const std::vector<std::vector<std::string> > &input_tensor_names);
void WriteCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops, const std::string & path);

void WriteDotCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                       const FuncGraphPtr &root,
                       const std::vector<std::vector<std::string>> &input_tensor_names,
                       const std::string & path);

void WriteDotCostGraph(const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                       const std::string & path);

typedef enum {
    other = 0,
    forward,
    backward,
    shared_param
} propagation_mode;

std::string PropagationModeStr(const propagation_mode mode);

typedef struct {
    size_t src;
    size_t dst;
    propagation_mode type;
    std::string note;
} propagation_t;



void RegisterPropagationLink(size_t src, size_t dst,
                             propagation_mode type, const std::string & note = "");

void RegisterMainOperator(size_t i_op);

std::vector<propagation_t> & GetPropagations();
std::vector<size_t> & GetMainOperators();

bool IsMainOperator(size_t i_op);

void DumpPropagations(const std::string & path, const std::vector<std::shared_ptr<OperatorInfo>> &ops); 
void WriteDotRecGraph(const Graph &graph, const std::string & path);

std::string RecGraphToStr(std::shared_ptr<Graph> graph);
void DumpRecGraph(std::shared_ptr<Graph> graph, const std::string &path);
void PrintRecGraph(std::shared_ptr<Graph> graph);

//void PrintCellGraph(PipelineCellGraph & cell_graph);
//void WriteCellGraph(const std::string & path, PipelineCellGraph & cell_graph);
//void WriteDotCellGraph(const std::string & path, PipelineCellGraph & cell_graph);

void TracePhaseInfo(const std::string & name, size_t changes = 0);
void DumpFinalResults();
void CheckGroups(const std::vector<std::shared_ptr<OperatorInfo>> &ops);
size_t OpNameToId(const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                  const std::shared_ptr<OperatorInfo> & op);
void PrintRemaining(const std::shared_ptr<Graph> &graph,
                    const std::vector<std::shared_ptr<OperatorInfo>> &ops,
                    const std::vector<std::vector<std::string>> &input_tensor_names,
                    const std::shared_ptr<std::vector<size_t>> &index_list,
                    const std::shared_ptr<std::vector<size_t>> &no_stra_op_list);

}
}

#endif // PARALLEL_AUTO_DEBUG_H_
