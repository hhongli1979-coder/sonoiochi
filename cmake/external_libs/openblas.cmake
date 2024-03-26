set(OpenBlas_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2 -DBUILD_SHARED_LIBS")
set(OpenBlas_CFLAGS "-D_FORTIFY_SOURCE=2 -O2 -DBUILD_SHARED_LIBS")

if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/OpenBLAS/repository/archive/v0.3.21.tar.gz")
    set(SHA256 "1ada7a1758a226b5d15668a7fc8445524f1e280b253064e4594106ad57ec90cf")
else()
    set(REQ_URL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.21/OpenBLAS-0.3.21.tar.gz")
    set(SHA256 "f36ba3d7a60e7c8bcc54cd9aaa9b1223dd42eaf02c811791c37e8ca707c241ca")
endif()

mindspore_add_pkg(openblas
        VER 0.3.21
        LIBS openblas
        URL ${REQ_URL}
        SHA256 ${SHA256}
        CMAKE_OPTION -DBUILD_TESTING=OFF
        -DBUILD_BFLOAT16=1
        -DBUILD_SHARED_LIBS=1)


get_property(dirs DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY INCLUDE_DIRECTORIES)
message(WARNING ">>> before add include_directories, openblas include_dirs=${dirs}") #打印一下目录情况

include_directories(${openblas_INC})
get_property(dirs DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY INCLUDE_DIRECTORIES)
message(WARNING ">>> after add include_directories, openblas include_dirs=${dirs}") #打印一下目录情况

add_library(mindspore::openblas ALIAS openblas::openblas)