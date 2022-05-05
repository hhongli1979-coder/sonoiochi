//
// Created by jiaorui on 3/22/22.
//

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_FFTS_OPTIMIZATION_H
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_FFTS_OPTIMIZATION_H

#include <vector>
#include <string>
#include <map>
#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "plugin/device/ascend/optimizer/buffer_fusion/fusion_base_pass.h"
#include "ir/anf.h"
#include "backend/common/optimizer/pass.h"
#include "backend/common/optimizer/fusion_id_allocator.h"
#include "runtime/device/kernel_info.h"
#include "kernel/kernel.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace opt {
class FFTSOptimization : public PassWithSwitch {
 public:
  FFTSOptimization() : PassWithSwitch("FFTSOptimization") {}
  ~FFTSOptimization() override = default;

 protected:
  bool RunPass(const FuncGraphPtr &graph) override;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_FFTS_OPTIMIZATION_H
