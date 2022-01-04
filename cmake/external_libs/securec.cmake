set(securec_USE_STATIC_LIBS ON)

set(REQ_URL "https://gitee.com/openeuler/libboundscheck/repository/archive/v1.1.10.tar.gz")
set(MD5 "f3db321939ae17527b8939651f7e1c8b")

string(REPLACE "/mindspore/lite" "" MS_TOP_DIR ${CMAKE_SOURCE_DIR})
set(CMAKE_OPTION -DCMAKE_C_COMPILER=${FLATC_GCC_COMPILER} -DCMAKE_CXX_COMPILER=${FLATC_GXX_COMPILER})
# -DTARGET_OHOS_LITE=OFF)
if(WIN32 AND NOT MSVC)
    set(securec_USE_STATIC_LIBS ON)
endif()

if(APPLE)
    set(flatbuffers_CXXFLAGS "${securec_CXXFLAGS} -Wno-deprecated")
endif()

mindspore_add_pkg(securec
        VER 1.1.10
        LIBS securec
        URL ${REQ_URL}
        MD5 ${MD5}
        CMAKE_OPTION ${CMAKE_OPTION}
        PATCHES ${MS_TOP_DIR}/third_party/patch/securec/securec.patch002
        )

include_directories(${securec_INC})
include_directories(${securec_INC}/../)
add_library(mindspore::securec ALIAS securec::securec)
