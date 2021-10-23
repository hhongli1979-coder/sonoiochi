#ifndef MINDSPORE_CORE_OPS_BINCOUNTT_H
#define MINDSPORE_CORE_OPS_BINCOUNTT_H

#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
constexpr auto kNameBincountt = "Bincountt";

class MS_CORE_API Bincountt : public PrimitiveC {
 public:
  Bincountt() : PrimitiveC(kNameBincountt) { InitIOName({"array","size","weights"}, {"bins"}); }
  ~Bincountt() = default;
  MS_DECLARE_PARENT(Bincountt, PrimitiveC);
};

AbstractBasePtr BincounttInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_BINCOUNTT_H
