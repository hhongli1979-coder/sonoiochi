#include "backend/optimizer/graph_kernel/model/node.h"
#include "backend/optimizer/graph_kernel/model/op_node.h"
#include "backend/optimizer/graph_kernel/model/op_register.h"

namespace mindspore::graphkernel::inner {

OpRegistry &OpRegistry::Instance() {
  static OpRegistry instance{};
  return instance;
}

}