include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/backend)
add_subdirectory(kernel_compiler)
add_subdirectory(session)
add_subdirectory(optimizer)