set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -I/usr/local/include -std=c++17 \
    -Wall -Wno-deprecated-declarations -fPIC -fpermissive -fvisibility=default")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -I/usr/local/include \
    -Wall -Wno-deprecated-declarations -fPIC -fvisibility=default")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/)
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

set(MINDRT_SRC_COMMON
        ${CMAKE_CURRENT_SOURCE_DIR}/src/mindrt.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/actor/actor.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/actor/actormgr.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/actor/aid.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/actor/actorpolicy.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/async/future.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/async/uuid_base.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/async/uuid_generator.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/thread/actor_threadpool.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/thread/core_affinity.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/thread/threadpool.cc
        )

if((BUILD_LITE))
    add_library(mindrt_mid OBJECT ${MINDRT_SRC_COMMON})
endif()

if(NOT(BUILD_LITE))
    add_definitions(-DHTTP_ENABLED)
    add_definitions(-DSSL_ENABLED)
    add_definitions(-DUSE_FUSE_CAL)
    if((${CMAKE_SYSTEM_NAME} MATCHES "Linux"))
        file(GLOB MINDRT_SRC_FUSE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/src/actor/*.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/src/async/*.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/src/decrypt/*.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/src/decrypt/harescrypto/*.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/src/decrypt/osscrypto/*.c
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
        add_library(mindrt_mid OBJECT ${MINDRT_SRC_FUSE})
        target_link_libraries(mindrt_mid PRIVATE mindspore::protobuf_c mindspore::cjson
                              mindspore::crypto mindspore::ssl)
    else()
        add_library(mindrt_mid OBJECT ${MINDRT_SRC_COMMON})
    endif()
endif()

