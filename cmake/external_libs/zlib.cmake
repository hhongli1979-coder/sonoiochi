if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/zlib/repository/archive/v1.2.12.tar.gz")
    set(MD5 "05d8ac8effc97de1a3344e2263e31e40")
else()
    set(REQ_URL "https://github.com/madler/zlib/archive/v1.2.12.tar.gz")
    set(MD5 "db5b7326d4e0dbcbd1981b640d495c9b")
endif()

mindspore_add_pkg(zlib
        VER 1.2.12
        LIBS z
        URL ${REQ_URL}
        MD5 ${MD5}
        CMAKE_OPTION -DCMAKE_BUILD_TYPE:STRING=Release
        PATCHES ${CMAKE_SOURCE_DIR}/third_party/patch/zlib/CVE-2018-25032.patch
        PATCHES ${CMAKE_SOURCE_DIR}/third_party/patch/zlib/CVE-2022-37434.patch)

include_directories(${zlib_INC})
add_library(mindspore::z ALIAS zlib::z)
