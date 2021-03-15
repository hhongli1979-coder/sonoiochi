# add shared link library

add_compile_definitions(GEN_SCHEMA_DEF)
set(COMMON_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/log_adapter.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ops/ops_def.cc
        )
add_executable(schema_gen
    ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/schema_gen.cc
    ${COMMON_SRC})

add_custom_target(gen_ops ALL
                  COMMAND ${CMAKE_BINARY_DIR}/tools/schema_gen/schema_gen
                  COMMAND cp \"${CMAKE_BINARY_DIR}/tools/schema_gen/ops.fbs\" \"${CMAKE_CURRENT_SOURCE_DIR}/schema/\")

add_dependencies(gen_ops schema_gen)
