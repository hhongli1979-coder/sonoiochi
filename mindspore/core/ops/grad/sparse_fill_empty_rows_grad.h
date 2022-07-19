#ifndef MINDSPORE_CORE_OPS_GRAD_SPARSE_FILL_EMPTY_ROWS_GRAD_H_
#define MINDSPORE_CORE_OPS_GRAD_SPARSE_FILL_EMPTY_ROWS_GRAD_H_
#include <map>
#include <memory>
#include <vector>
#include <string>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"



namespace mindspore {
namespace ops {
constexpr auto kNameSparseFillEmptyRowsGrad = "SparseFillEmptyRowsGrad";
class MIND_API SparseFillEmptyRowsGrad : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(SparseFillEmptyRowsGrad);
  SparseFillEmptyRowsGrad() : BaseOperator(kNameSparseFillEmptyRowsGrad) { 
    InitIOName({"reverse_index_map","grad_values"}, 
               {"y_values","y_default_value"}); 
  }
  void Init() const {}
};
abstract::AbstractBasePtr SparseFillEmptyRowsGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                             const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif



