SET(Protobuf_USE_STATIC_LIBS ON)
if(BUILD_LITE)
    set(protobuf_c_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
            -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
    set(protobuf_c_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
                -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
else()
    if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
        set(protobuf_c_CFLAGS "-fstack-protector-all -Wno-uninitialized -Wno-unused-parameter -fPIC \
                    -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        set(protobuf_c_CXXFLAGS "-fstack-protector-all -Wno-uninitialized -Wno-unused-parameter -fPIC \
                            -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
    elseif(${CMAKE_SYSTEM_NAME} MATCHES "Windows")
        set(protobuf_c_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
                    -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        set(protobuf_c_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
                            -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
    else()
        set(protobuf_c_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
                    -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        set(protobuf_c_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter \
                            -fPIC -fvisibility=hidden -D_FORTIFY_SOURCE=2 -O2")
        if(NOT ENABLE_GLIBCXX)
            set(protobuf_c_CXXFLAGS "${protobuf_c_CXXFLAGS} -D_GLIBCXX_USE_CXX11_ABI=0")
        endif()
    endif()
endif()

set(protobuf_c_LDFLAGS "-Wl,-z,relro,-z,now,-z,noexecstack -fpermissive")
set(_ms_tmp_CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS})
set(CMAKE_CXX_FLAGS ${_ms_tmp_CMAKE_CXX_FLAGS})
string(REPLACE " -Wall" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
string(REPLACE " -Werror" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
set(_ms_tmp_CMAKE_CFLAGS ${CMAKE_C_FLAGS})
set(CMAKE_CFLAGS ${_ms_tmp_CMAKE_C_FLAGS})
string(REPLACE " -Wall" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
string(REPLACE " -Werror" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
if(ENABLE_GITEE)
    MESSAGE("To Update")
    #set(REQ_URL "https://gitee.com/mirrors/nccl/repository/archive/v2.7.6-1.tar.gz")
    #set(MD5 "220d232b30cb9bff2e54219399b9f6fb")
else()
    set(REQ_URL "https://github.com/protobuf-c/protobuf-c/archive/refs/tags/v1.4.0.tar.gz")
    set(MD5 "277a6c23b3721c39e7e52c3b22b38414")
endif()

if(EXISTS ${protobuf_ROOT}/lib64)
  set(_FINDPACKAGE_PROTOBUF_CONFIG_DIR "${protobuf_ROOT}/lib64/cmake/protobuf")
else()
  set(_FINDPACKAGE_PROTOBUF_CONFIG_DIR "${protobuf_ROOT}/lib/cmake/protobuf")
endif()

find_program(PROTOC_EXE  NAMES "protoc" PATHS ${protobuf_INC}/../bin NO_DEFAULT_PATH)
find_library(PROTO_BUF_LIB NAMES "libprotobuf.a" PATHS ${protobuf_INC}/../lib NO_DEFAULT_PATH)
find_library(PROTOC_LIB NAMES "libprotoc.a" PATHS ${protobuf_INC}/../lib NO_DEFAULT_PATH)

mindspore_add_pkg(protobuf_c
        VER 1.4.0
        LIBS protobuf-c
        URL ${REQ_URL}
        MD5 ${MD5}
        EXE protoc-gen-c
        CMAKE_PATH build-cmake/
        INSTALL_INCS build/include/protobuf-c/*
        CMAKE_OPTION -DBUILD_TESTS=OFF -DBUILD_PROTOC=ON -DBUILD_PROTO3=OFF
        -DPROTOBUF_PROTOC_LIBRARY=${PROTOC_LIB}
        -DPROTOBUF_LIBRARY=${PROTO_BUF_LIB}
        -DPROTOBUF_INCLUDE_DIR=${protobuf_INC}
        -DPROTOBUF_PROTOC_EXECUTABLE=${PROTOC_EXE}
        -DBUILD_SHARED_LIBS=OFF)
include_directories(${protobuf_c_INC})
add_library(mindspore::protobuf_c ALIAS protobuf_c::protobuf-c)
