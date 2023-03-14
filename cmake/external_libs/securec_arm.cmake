set(securec_arm_USE_STATIC_LIBS ON)

# libboundscheck-v1.1.11
set(REQ_URL "https://gitee.com/openeuler/libboundscheck/repository/archive/v1.1.11.zip")
set(SHA256 "7a5dd1c69d92768f0b59eccf44700339efefb4634bd9368ad541d18576398ab5")

string(REPLACE "/mindspore/lite" "" MS_TOP_DIR ${CMAKE_SOURCE_DIR})

mindspore_add_pkg(securec_arm
        VER 1.1.11
        LIBS securec
        URL ${REQ_URL}
        SHA256 ${SHA256}
        CMAKE_OPTION
        -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        PATCHES ${MS_TOP_DIR}/third_party/patch/securec/securec.patch001
        )

include_directories(${securec_INC})
include_directories(${securec_INC}/../)
add_library(mindspore::securec_arm ALIAS securec_arm::securec)