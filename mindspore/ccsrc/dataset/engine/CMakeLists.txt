add_subdirectory(datasetops)
add_subdirectory(opt)
if (NOT ENABLE_ANDROID)
  add_subdirectory(gnn)
endif()
add_subdirectory(perf)
if (ENABLE_TDTQUE)
  add_subdirectory(tdt)
endif ()

file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)
add_library(engine OBJECT
    execution_tree.cc
    data_buffer.cc
    data_schema.cc
    dataset_iterator.cc
    data_helper.cc
    )
target_include_directories(engine PRIVATE ${pybind11_INCLUDE_DIRS})

if (ENABLE_TDTQUE)
  add_dependencies(engine engine-datasetops engine-datasetops-source engine-tdt engine-opt engine-perf)
else()
  add_dependencies(engine engine-datasetops engine-datasetops-source engine-opt engine-perf)
endif ()

# FIXME, gnn depends on mindrecord
if (NOT ENABLE_ANDROID)
  add_dependencies(engine engine-gnn)
endif()
