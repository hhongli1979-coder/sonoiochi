include_directories(${CMAKE_SOURCE_DIR}/mindspore/core/mindrt/include)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/core/mindrt/src)

file(GLOB_RECURSE SCHEDULER_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "global_scheduler/*.cc"
        "local_scheduler/*.cc"
        )

set_property(SOURCE ${SCHEDULER_SRC_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_D_SCHEDULER)
add_library(_mindspore_scheduler_obj OBJECT ${SCHEDULER_SRC_LIST})
