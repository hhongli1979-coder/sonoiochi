include_directories(${CMAKE_CURRENT_SOURCE_DIR}/)
include_directories(${TOP_DIR}/mindspore/)
include_directories(${CORE_DIR})
add_executable(executor main.cc 
               ${CMAKE_CURRENT_SOURCE_DIR}/add_operator_populate.cc 
               ${CMAKE_CURRENT_SOURCE_DIR}/assert_operator_populate.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/arithmetic_operator_populate.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/operator_populate_register.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/executor.cc )

add_dependencies(executor mindspore_core)

target_link_libraries(executor
        mindspore-lite
        mindspore_core)
