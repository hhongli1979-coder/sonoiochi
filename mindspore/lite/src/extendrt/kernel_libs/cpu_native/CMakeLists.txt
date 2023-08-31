set(MSLITE_EXTEND_NNACL_KERNEL_LIB_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/nnacl/nnacl_lib.cc
        )

set(MSLITE_EXTEND_DEFAULT_KERNEL_LIB_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_mod/cnode_infer_manager.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_mod/kernel_mod_kernel.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_mod/kernel_mod_kernel_lib.cc)

add_library(cpu_native_mid OBJECT
        ${MSLITE_EXTEND_NNACL_KERNEL_LIB_SRC}
        ${MSLITE_EXTEND_DEFAULT_KERNEL_LIB_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/cpu_native_backend.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/compile_result.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/compile_result_builder.cc
        )
