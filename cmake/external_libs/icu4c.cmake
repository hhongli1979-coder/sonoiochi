set(LIB_ICU_COMMON icuuc)
set(LIB_ICU_DATA icudata)
set(LIB_ICU_I18N icui18n)

if(ENABLE_GITEE_EULER)
    set(GIT_REPOSITORY "https://gitee.com/src-openeuler/icu.git")
    set(GIT_TAG "openEuler-22.03-LTS")
    set(MD5 "fa4070da839ce75469a8de962f2a0c2a")
    set(ICU4C_SRC "${TOP_DIR}/build/mindspore/_deps/icu4c-src/icu4c")
    set(ICU4C_TAR_SRC "${TOP_DIR}/build/mindspore/_deps/icu4c-src")
    __download_pkg_with_git(icu4c ${GIT_REPOSITORY} ${GIT_TAG} ${MD5})
    execute_process(COMMAND mkdir ${ICU4C_SRC})
    execute_process(COMMAND tar -xf ${ICU4C_TAR_SRC}/icu4c-69_1-src.tgz --strip-components 1 -C ${ICU4C_SRC})
else()
if(ENABLE_GITEE)
    set(REQ_URL "https://gitee.com/mirrors/icu/repository/archive/release-69-1.tar.gz")
    set(MD5 "9f218f0eee9d49831e7e48fd136e689c")
else()
    set(REQ_URL "https://github.com/unicode-org/icu/archive/release-69-1.tar.gz")
    set(MD5 "135125f633864285d637db5c01e0388b")
endif()
endif()

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    message("icu4c thirdparty do not support windows currently.")
else()
    set(JSON_FILE "{ \n\
  \"strategy\": \"additive\",\n\
  \"featureFilters\": {\n\
    \"normalization\": \"include\"\n\
  }\n\
}\
    ")
    file(WRITE ${CMAKE_BINARY_DIR}/icu4c_filter.json ${JSON_FILE})
    if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
        set(PATCHES ${CMAKE_SOURCE_DIR}/third_party/patch/icu4c/icu4c.patch01)
        set(CONFIGURE_COMMAND ./icu4c/source/runConfigureICU MacOSX --disable-tests
                              --disable-samples --disable-icuio --disable-extras
                              ICU_DATA_FILTER_FILE=${CMAKE_BINARY_DIR}/icu4c_filter.json)

    else()
        set(PATCHES ${TOP_DIR}/third_party/patch/icu4c/icu4c.patch01)
        set(CONFIGURE_COMMAND ./icu4c/source/runConfigureICU Linux --enable-rpath --disable-tests --disable-samples
                              --disable-icuio --disable-extras
                              ICU_DATA_FILTER_FILE=${CMAKE_BINARY_DIR}/icu4c_filter.json)
    endif()

  mindspore_add_pkg(
    ICU
    VER 67.1
    LIBS uc data i18n
    URL ${REQ_URL}
    MD5 ${MD5}
    PATCHES ${PATCHES}
    CONFIGURE_COMMAND ${CONFIGURE_COMMAND}
    GEN_CMAKE_CONFIG
    TARGET_ALIAS mindspore::icuuc ICU::uc
    TARGET_ALIAS mindspore::icudata ICU::data
    TARGET_ALIAS mindspore::icui18n ICU::i18n)

  if(CMAKE_SYSTEM_NAME MATCHES "Darwin" AND NOT MS_ICU_PREFER_SYSTEM)
    include(${CMAKE_SOURCE_DIR}/cmake/change_rpath.cmake)
    changerpath($<TARGET_FILE:ICU::uc> ${LIB_ICU_COMMON} "libicuuc;libicudata")
    changerpath($<TARGET_FILE:ICU::data> ${LIB_ICU_DATA} "libicudata")
    changerpath($<TARGET_FILE:ICU::i18n> ${LIB_ICU_I18N} "libicuuc;libicudata;libicui18n")
  endif()
  add_definitions(-DENABLE_ICU4C)
endif()
