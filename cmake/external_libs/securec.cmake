mindspore_add_pkg(securec
        VER 1.1.10
        LIBS sec
        URL https://gitee.com/openeuler/bounds_checking_function/repository/archive/v1.1.10.tar.gz
        MD5 0782dd2351fde6920d31a599b23d8c91
        PATCHES ${CMAKE_SOURCE_DIR}/third_party/patch/securec/securec.patch001
        CMAKE_OPTION " "
        )
include_directories(${securec_INC})
add_library(mindspore::securec ALIAS securec::sec)