//
// Created by x00576303 on 2022/5/13.
//

#ifndef LITE_MUL_REDUCE_FUSION_H
#define LITE_MUL_REDUCE_FUSION_H

#include "backend/common/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
class MulReduceFusion : public PatternProcessPass {
 public:
  explicit MulReduceFusion(const std::string &name = "MulReduceFusion", bool multigraph = true)
      : PatternProcessPass(name, multigraph) {}
  ~MulReduceFusion() override = default;

 private:
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;
};
}  // namespace opt
}  // namespace mindspore
#endif  // LITE_MUL_REDUCE_FUSION_H
