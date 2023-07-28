#include <opcode.h>
#include "opcode_util.h"

namespace mindspore {
namespace jit {
namespace graph {
namespace code {

#define DEF_OPCODE_ATTR(code, flag) kOpcodes[code] = {#code, flag, code}

const Opcode &GetOpcodeInfo(int op) {
  static Opcode kOpcodes[255] = {"", 0, 0};
  if (!kOpcodes[0].name_.empty()) {
    return kOpcodes[op];
  }
  kOpcodes[0] = Opcode();
  DEF_OPCODE_ATTR(POP_TOP, 0);
  DEF_OPCODE_ATTR(ROT_TWO, 0);
  DEF_OPCODE_ATTR(ROT_THREE, 0);
  DEF_OPCODE_ATTR(ROT_FOUR, 0);
  DEF_OPCODE_ATTR(DUP_TOP, 0);
  DEF_OPCODE_ATTR(DUP_TOP_TWO, 0);
  DEF_OPCODE_ATTR(NOP, 0);
  DEF_OPCODE_ATTR(UNARY_POSITIVE, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(UNARY_NEGATIVE, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(UNARY_NOT, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(UNARY_INVERT, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_MATRIX_MULTIPLY, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_MULTIPLY, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_MODULO, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_POWER, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_ADD, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_SUBTRACT, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_FLOOR_DIVIDE, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_TRUE_DIVIDE, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_LSHIFT, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_RSHIFT, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_AND, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_XOR, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(BINARY_OR, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(INPLACE_MATRIX_MULTIPLY, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_MULTIPLY, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_MODULO, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_POWER, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_ADD, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_SUBTRACT, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_FLOOR_DIVIDE, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_TRUE_DIVIDE, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_LSHIFT, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_RSHIFT, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_AND, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_XOR, kMsUnsupport);
  DEF_OPCODE_ATTR(INPLACE_OR, kMsUnsupport);
  DEF_OPCODE_ATTR(BUILD_TUPLE, kGeneralNoSideEffect | kNoSideEffect);
  DEF_OPCODE_ATTR(BUILD_LIST, kGeneralNoSideEffect | kNoSideEffect | kMsUnsupport);
  DEF_OPCODE_ATTR(BUILD_SET, kGeneralNoSideEffect | kMsUnsupport);
  DEF_OPCODE_ATTR(BUILD_MAP, kGeneralNoSideEffect | kMsUnsupport);
  DEF_OPCODE_ATTR(BUILD_SLICE, kGeneralNoSideEffect | kNoSideEffect);
  DEF_OPCODE_ATTR(BUILD_CONST_KEY_MAP, kGeneralNoSideEffect | kMsUnsupport);
  DEF_OPCODE_ATTR(BUILD_STRING, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(LIST_TO_TUPLE, kGeneralNoSideEffect | kNoSideEffect);
  DEF_OPCODE_ATTR(LIST_APPEND, kMsUnsupport);
  DEF_OPCODE_ATTR(LIST_EXTEND, kMsUnsupport);
  DEF_OPCODE_ATTR(DICT_MERGE, kMsUnsupport);
  DEF_OPCODE_ATTR(DICT_UPDATE, kMsUnsupport);
  DEF_OPCODE_ATTR(SET_UPDATE, kMsUnsupport);
  DEF_OPCODE_ATTR(SET_ADD, kMsUnsupport);
  DEF_OPCODE_ATTR(MAP_ADD, kMsUnsupport);
  DEF_OPCODE_ATTR(COMPARE_OP, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(IS_OP, kGeneralNoSideEffect | kNoSideEffect | kMsUnsupport);
  DEF_OPCODE_ATTR(CONTAINS_OP, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(LOAD_CONST, kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(LOAD_CLASSDEREF, kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(LOAD_BUILD_CLASS, kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(LOAD_ASSERTION_ERROR, kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(GET_ITER, kMsUnsupport);
  DEF_OPCODE_ATTR(GET_YIELD_FROM_ITER, kMsUnsupport);
  DEF_OPCODE_ATTR(GET_AWAITABLE, kMsUnsupport);
  DEF_OPCODE_ATTR(GET_AITER, kMsUnsupport);
  DEF_OPCODE_ATTR(GET_ANEXT, kMsUnsupport);
  DEF_OPCODE_ATTR(YIELD_VALUE, kMsUnsupport);
  DEF_OPCODE_ATTR(YIELD_FROM, kMsUnsupport);
  DEF_OPCODE_ATTR(PRINT_EXPR, kMsUnsupport);
  DEF_OPCODE_ATTR(IMPORT_STAR, kMsUnsupport);
  DEF_OPCODE_ATTR(POP_BLOCK, kMsUnsupport);
  DEF_OPCODE_ATTR(POP_EXCEPT, kMsUnsupport);
  DEF_OPCODE_ATTR(UNPACK_SEQUENCE, kMsUnsupport);
  DEF_OPCODE_ATTR(UNPACK_EX, kMsUnsupport);
  DEF_OPCODE_ATTR(EXTENDED_ARG, 0);
  DEF_OPCODE_ATTR(FORMAT_VALUE, kMsUnsupport);
  DEF_OPCODE_ATTR(WITH_EXCEPT_START, kMsUnsupport);
  DEF_OPCODE_ATTR(SETUP_ANNOTATIONS, kMsUnsupport);
  DEF_OPCODE_ATTR(SETUP_ASYNC_WITH, kMsUnsupport);
  DEF_OPCODE_ATTR(BEFORE_ASYNC_WITH, kMsUnsupport);
  DEF_OPCODE_ATTR(END_ASYNC_FOR, kMsUnsupport);
  DEF_OPCODE_ATTR(BINARY_SUBSCR, kGeneralNoSideEffect);
  DEF_OPCODE_ATTR(STORE_SUBSCR, kMsUnsupport);
  DEF_OPCODE_ATTR(DELETE_SUBSCR, kMsUnsupport);
  DEF_OPCODE_ATTR(LOAD_NAME, kNamed | kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(STORE_NAME, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(DELETE_NAME, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(LOAD_GLOBAL, kNamed | kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(STORE_GLOBAL, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(DELETE_GLOBAL, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(LOAD_METHOD, kNamed | kGeneralNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(LOAD_ATTR, kNamed | kGeneralNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(STORE_ATTR, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(DELETE_ATTR, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(IMPORT_NAME, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(IMPORT_FROM, kNamed | kMsUnsupport);
  DEF_OPCODE_ATTR(CALL_FUNCTION, kCall);
  DEF_OPCODE_ATTR(CALL_FUNCTION_KW, kCall);
  DEF_OPCODE_ATTR(CALL_FUNCTION_EX, kCall);
  DEF_OPCODE_ATTR(CALL_METHOD, kCall);
  DEF_OPCODE_ATTR(MAKE_FUNCTION, kGeneralNoSideEffect | kNoSideEffect);
  DEF_OPCODE_ATTR(LOAD_CLOSURE, kCellAccess | kGeneralNoSideEffect | kNoSideEffect | kLoad);
  DEF_OPCODE_ATTR(LOAD_DEREF, kCellAccess | kGeneralNoSideEffect | kNoSideEffect | kLoad | kMsUnsupport);
  DEF_OPCODE_ATTR(STORE_DEREF, kCellAccess | kMsUnsupport);
  DEF_OPCODE_ATTR(DELETE_DEREF, kCellAccess | kMsUnsupport);
  DEF_OPCODE_ATTR(LOAD_FAST, kLocalAccess | kLoad);
  DEF_OPCODE_ATTR(STORE_FAST, kLocalAccess);
  DEF_OPCODE_ATTR(DELETE_FAST, kLocalAccess);
  DEF_OPCODE_ATTR(SETUP_WITH, kJRel | kMsUnsupport);
  DEF_OPCODE_ATTR(SETUP_FINALLY, kJRel | kMsUnsupport);
  DEF_OPCODE_ATTR(FOR_ITER, kJRel | kMsUnsupport);
  DEF_OPCODE_ATTR(JUMP_FORWARD, kJRel | kNoFall);
  DEF_OPCODE_ATTR(JUMP_IF_NOT_EXC_MATCH, kJAbs);
  DEF_OPCODE_ATTR(JUMP_IF_FALSE_OR_POP, kJAbs);
  DEF_OPCODE_ATTR(JUMP_IF_TRUE_OR_POP, kJAbs);
  DEF_OPCODE_ATTR(POP_JUMP_IF_FALSE, kJAbs);
  DEF_OPCODE_ATTR(POP_JUMP_IF_TRUE, kJAbs);
  DEF_OPCODE_ATTR(JUMP_ABSOLUTE, kJAbs | kNoFall);
  DEF_OPCODE_ATTR(RERAISE, kNoFall | kMsUnsupport);
  DEF_OPCODE_ATTR(RETURN_VALUE, kNoFall | kMsUnsupport);
  DEF_OPCODE_ATTR(RAISE_VARARGS, kNoFall | kMsUnsupport);
  return kOpcodes[op];
}

#undef DEF_OPCODE_ATTR

}  // namespace code
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
