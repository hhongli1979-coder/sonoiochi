if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    set(TIFF_CXXFLAGS "-fstack-protector-all -Wno-uninitialized -Wno-unused-parameter -Wno-unused-result \
      -Wno-unused-but-set-variable -D_FORTIFY_SOURCE=2 -O2")
    set(TIFF_CFLAGS "-fstack-protector-all -Wno-uninitialized -Wno-unused-parameter -Wno-unused-result \
      -Wno-unused-but-set-variable -D_FORTIFY_SOURCE=2 -O2")
else()
    set(TIFF_CXXFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter -Wno-unused-result \
          -Wno-unused-but-set-variable -D_FORTIFY_SOURCE=2 -O2")
    set(TIFF_CFLAGS "-fstack-protector-all -Wno-maybe-uninitialized -Wno-unused-parameter -Wno-unused-result \
          -Wno-unused-but-set-variable -D_FORTIFY_SOURCE=2 -O2")
    if(${CMAKE_SYSTEM_NAME} MATCHES "Windows")
        set(TIFF_CFLAGS "${TIFF_CFLAGS} -Wno-int-to-pointer-cast -Wno-implicit-fallthrough -Wno-pointer-to-int-cast")
    endif()
endif()

set(TIFF_LDFLAGS "-Wl,-z,relro,-z,now,-z,noexecstack")

if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/libtiff/repository/archive/v4.2.0.tar.gz")
    set(MD5 "1b8f32e39940ffbdac3638f7081ba9e0")
else()
    set(REQ_URL "http://download.osgeo.org/libtiff/tiff-4.2.0.tar.gz")
    set(MD5 "2bbf6db1ddc4a59c89d6986b368fc063")
endif()

mindspore_add_pkg(TIFF
        VER 4.2.0
        LIBS TIFF
        URL ${REQ_URL}
        MD5 ${MD5}
        CMAKE_PKG_NO_COMPONENTS
        GEN_CMAKE_CONFIG
        CMAKE_OPTION -DCMAKE_BUILD_TYPE=Release -Djbig=OFF -Dlzma=OFF -Djpeg12=OFF -Dzstd=OFF -Dpixarlog=OFF
        -Dold-jpeg=OFF -Dwebp=OFF -DBUILD_SHARED_LIBS=OFF -Dlibdeflate=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        PATCHES ${TOP_DIR}/third_party/patch/libtiff/CVE-2022-0561_and_CVE-2022-0562.patch001
        PATCHES ${TOP_DIR}/third_party/patch/libtiff/CVE-2022-0908.patch002)
