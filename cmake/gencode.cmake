if("${PYTHON_EXECUTABLE}" STREQUAL "")
    set(PYTHON_EXECUTABLE "python")
else()
    set(PYTHON_EXECUTABLE "${PYTHON_EXECUTABLE}")
endif()

# generate operation definition code, include python/mindspore/ops/auto_generate/gen_ops_def.py
# and ops/op_def/auto_generate/gen_ops_def.cc
execute_process(COMMAND "${PYTHON_EXECUTABLE}"
        "${OPS_DIR}/../../mindspore/python/mindspore/ops_generate/gen_ops.py"
        RESULT_VARIABLE STATUS)
if(NOT STATUS EQUAL "0")
    message(FATAL_ERROR "Generate operator python/c++ definitions FAILED.")
else()
    message("Generate operator python/c++ definitions SUCCESS!")
endif()

add_custom_target(generated_code DEPENDS
    "${OPS_DIR}/../../mindspore/python/mindspore/ops/auto_generate/gen_ops_def.py"
    "${OPS_DIR}/../../mindspore/python/mindspore/ops/auto_generate/cpp_create_prim_instance_helper.py"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_deprecated_ops_def.cc"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_lite_ops.cc"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_a.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_b.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_c.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_d.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_e.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_f.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_g.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_h.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_i.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_k.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_l.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_m.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_n.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_o.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_p.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_q.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_r.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_s.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_t.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_u.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_v.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_w.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_x.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_name_z.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_b.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_e.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_f.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_h.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_k.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_n.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_o.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_p.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_q.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_u.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_v.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_w.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_x.h"
    "${OPS_DIR}/../../mindspore/ops/op_def/auto_generate/gen_ops_primitive_z.h")
