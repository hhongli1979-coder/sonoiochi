#include <vector>
#include "expr.hpp"
#include "topological.hpp"
#include "schema/inner/model_generated.h"

using namespace mindspore;

class Export {
public:
void MakeMs(EXPR *expr);
virtual ~Export();
TGraph *graph_;
std::unique_ptr<schema::CNodeT> ConvNode(EXPR *expr);

private:
int ExportInit(std::string name, std::string version);
std::vector<int> Sort(EXPR *expr);
std::vector<EXPR *> vertex_;
schema::MetaGraphT *meta_graph_=nullptr;
};