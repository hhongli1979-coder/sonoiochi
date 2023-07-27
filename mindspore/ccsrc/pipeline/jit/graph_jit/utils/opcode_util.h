#ifndef MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_OPCODE_UTIL_H
#define MINDSPORE_CCSRC_PIPELINE_GRAPH_JIT_OPCODE_UTIL_H

#include <string>

namespace mindspore {
namespace jit {
namespace graph {
namespace code {

enum OpcodeFlag {
  kNamed = 1 << 0,        // has co_names
  kJRel = 1 << 1,         // is jump releative
  kJAbs = 1 << 2,         // is jump absolute
  kCall = 1 << 3,         // call function opcode
  kCellAccess = 1 << 4,   // cell and free access operations
  kLocalAccess = 1 << 5,  // local variable access operations
  kNoFall = 1 << 6,       // jump or return or raise operation
  /**
   * Generally or literally, no object is modified, only return new object.
   * But it maybe changed because of user-defined function
   * this flag used to optimize local variable
   */
  kGeneralNoSideEffect = 1 << 7,
  // can't modify any object
  kNoSideEffect = 1 << 8,
  kLoad = 1 << 9,
  kMsUnsupport = 1 << 10,  // mindspore support operation
};

struct Opcode {
  std::string name_ = "unkonw opcode";
  int flag_ = 0;
  int code_ = 0;
  bool operator==(const Opcode &o) { return code_ == o.code_; }
  bool operator!=(const Opcode &o) { return code_ != o.code_; }
  constexpr operator int() const { return code_; }
};

const Opcode &GetOpcodeInfo(int opcode);

}  // namespace code
}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif
