#ifndef MINDSPORE_CORE_OPS_MULTINOMIAL_WITH_REPLACEMENT_H
#define MINDSPORE_CORE_OPS_MULTINOMIAL_WITH_REPLACEMENT_H

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {

constexpr auto kNameMultinomialWithReplacement = "MultinomialWithReplacement";

class MS_CORE_API MultinomialWithReplacement: public BaseOperator{
 public:
  MIND_API_BASE_MEMBER(MultinomialWithReplacement);
  MultinomialWithReplacement() : BaseOperator(kNameMultinomialWithReplacement) { InitIOName({"x"}, {"y"}); }
  int64_t get_num_samples() const;
  int get_seed() const;
};

abstract::AbstractBasePtr MultinomialWithReplacementInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args);

}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_MULTINOMIAL_WITH_REPLACEMENT_H