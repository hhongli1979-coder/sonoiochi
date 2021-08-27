include_directories(${CMAKE_CURRENT_SOURCE_DIR}/sparsifier_helper)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB SPARSIFIER
        ${CMAKE_CURRENT_SOURCE_DIR}/sparsifier_helper/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
        )
set_property(SOURCE ${SPARSIFIER} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(sparsifier_mid OBJECT ${SPARSIFIER})

add_dependencies(sparsifier_mid fbs_src)
add_dependencies(sparsifier_mid fbs_inner_src)