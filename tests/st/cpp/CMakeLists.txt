include_directories(${PYTHON_INCLUDE_DIRS})
include_directories(${MS_CCSRC_PATH})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/stub/runtime/)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/minddata/dataset)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/core)
include_directories(${CMAKE_BINARY_DIR})
include_directories(${CUDA_INCLUDE_DIRS})

if(ENABLE_ACL)
    add_definitions(-D ENABLE_ACL)
endif()
file(GLOB_RECURSE CXX_ST_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cc)
add_executable(st_tests ${CXX_ST_SRC})
target_link_libraries(st_tests PRIVATE mindspore_shared_lib
  _c_dataengine
  mindspore::json
  mindspore::pybind11_module
  mindspore::protobuf
  mindspore::gtest
  mindspore::gmock
  $<$<BOOL:${USE_GLOG}>:mindspore::glog>)
target_link_options(st_tests PRIVATE -Wl,--unresolved-symbols=ignore-all)
set_target_properties(st_tests PROPERTIES SKIP_BUILD_RPATH TRUE RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})


set(glog_tgt mindspore::gtest)
get_target_property(_aliased ${glog_tgt} ALIASED_TARGET)
if(_aliased)
    set(glog_tgt ${_aliased})
endif()

foreach(_prop IMPORTED_LOCATION
    IMPORTED_LOCATION_RELEASE
    IMPORTED_LOCATION_DEBUG
    IMPORTED_LOCATION_NONE
    IMPORTED_LOCATION_NOCONFIG)
  get_target_property(gtest_LIBPATH ${glog_tgt} ${_prop})
  if(gtest_LIBPATH)
    break()
  endif()
endforeach()
file(COPY ${gtest_LIBPATH} DESTINATION ${CMAKE_CURRENT_SOURCE_DIR})
