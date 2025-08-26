set(OP_DEF_DIR ${OPS_DIR}/op_def)

include(${OPS_DIR}/../../cmake/gencode.cmake)

file(GLOB_RECURSE OP_DEF_SRC RELAITVE ${OPS_DIR} "${OP_DEF_DIR}/*.cc")
list(REMOVE_ITEM CORE_OPS_LIST "${OP_DEF_DIR}/prim_def.cc")