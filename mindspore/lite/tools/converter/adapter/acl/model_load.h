//
// Created by zhengyuanhua on 2021/12/22.
//

#ifndef LITE_MODEL_LOAD_H
#define LITE_MODEL_LOAD_H

#include <string>
#include <utility>
#include <vector>
#include <memory>
#include "backend/optimizer/common/pass.h"
#include "include/errorcode.h"
#include "include/api/types.h"
#include "include/registry/converter_context.h"
#include "cxx_api/model/acl/acl_model_options.h"
#include "tools/converter/adapter/acl/common/acl_types.h"
#include "tools/converter/converter_flags.h"
#include "ops/custom.h"

namespace mindspore {
namespace opt {
STATUS CreateAippInputs(const FuncGraphPtr &func_graph, const Buffer &om_data, AnfNodePtrList *aipp_inputs);
}
}
#endif  // LITE_MODEL_LOAD_H
