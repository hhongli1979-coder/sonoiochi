set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -I/usr/local/include -std=c++17 \
    -Wall -Wno-deprecated-declarations -fPIC -fpermissive -fvisibility=default")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/)
add_definitions(-DHTTP_ENABLED)
add_definitions(-DSSL_ENABLED)
file(GLOB MINDRT_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/actor/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/async/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/decrypt/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/evloop/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/exec/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/httpd/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/iomgr/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/pbjson/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ssl/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tcp/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/timer/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/thread/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/udp/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils/*.cc
    )

add_library(mindrt_mid OBJECT ${MINDRT_SRC})
