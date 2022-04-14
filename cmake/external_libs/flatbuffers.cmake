if(MSVC)
  set(Flatbuffers_CXXFLAGS "${CMAKE_CXX_FLAGS}")
  set(Flatbuffers_CFLAGS "${CMAKE_C_FLAGS}")
  set(Flatbuffers_LDFLAGS "${CMAKE_SHARED_LINKER_FLAGS}")
else()
  set(Flatbuffers_CXXFLAGS "-fPIE -D_FORTIFY_SOURCE=2 -O2 -fstack-protector-strong")
  set(Flatbuffers_CFLAGS "-fPIE -D_FORTIFY_SOURCE=2 -O2 -fstack-protector-strong")
endif()

if(WIN32)
  set(Flatbuffers_USE_STATIC_LIBS ON)
endif()
if(ENABLE_GITEE_EULER)
    set(GIT_REPOSITORY "https://gitee.com/src-openeuler/flatbuffers.git")
    set(GIT_TAG "openEuler-22.03-LTS")
    set(MD5 "f1c724296be49a29ded69278a9a770c7")
    set(FLATBUFFER_SRC "${TOP_DIR}/mindspore/lite/build/_deps/Flatbuffers-src")
    set(FLATBUFFER_DIR "${FLATBUFFER_SRC}/Flatbuffers-2.0.0")
    __download_pkg_with_git(flatbuffers ${GIT_REPOSITORY} ${GIT_TAG} ${MD5})
    execute_process(COMMAND tar -xf ${FLATBUFFER_SRC}/v2.0.0.tar.gz WORKING_DIRECTORY ${FLATBUFFER_SRC})

    foreach(_SUBMODULE_FILE ${PKG_SUBMODULES})
        STRING(REGEX REPLACE "(.+)_(.+)" "\\1" _SUBMODEPATH ${_SUBMODULE_FILE})
        STRING(REGEX REPLACE "(.+)/(.+)" "\\2" _SUBMODENAME ${_SUBMODEPATH})
        file(GLOB ${pkg_name}_INSTALL_SUBMODULE ${_SUBMODULE_FILE}/*)
        file(COPY ${${pkg_name}_INSTALL_SUBMODULE} DESTINATION ${${pkg_name}_SOURCE_DIR}/3rdparty/${_SUBMODENAME})
    endforeach()
else()
if(ENABLE_GITEE)
  set(REQ_URL "https://gitee.com/mirrors/flatbuffers/repository/archive/v2.0.0.tar.gz")
  set(MD5 "5c23d17c0486b81d4c11907e8f7bf36b")
else()
  set(REQ_URL "https://github.com/google/flatbuffers/archive/v2.0.0.tar.gz")
  set(MD5 "a27992324c3cbf86dd888268a23d17bd")
endif()
endif()

if(APPLE)
  set(Flatbuffers_CXXFLAGS "${Flatbuffers_CXXFLAGS} -Wno-deprecated")
endif()

if(APPLE)
  set(CMAKE_OPTION -DFLATBUFFERS_BUILD_TESTS=OFF -DCMAKE_INSTALL_LIBDIR=lib)
else()
  set(CMAKE_OPTION -DCMAKE_C_COMPILER=${FLATC_GCC_COMPILER} -DCMAKE_CXX_COMPILER=${FLATC_GXX_COMPILER}
    -DFLATBUFFERS_BUILD_TESTS=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release)
endif()
list(APPEND CMAKE_OPTION -DCMAKE_POSITION_INDEPENDENT_CODE=ON)

if(MS_FLATBUFFERS_LIB_TARGET)
  set(_flatbuffer_lib_name ${MS_FLATBUFFERS_LIB_TARGET})
elseif(MS_PREFER_SYSTEM_PKGS OR MS_FLATBUFFERS_PREFER_SYSTEM)
  # Most Linux distributions are likely to ship at least the shared library
  set(_flatbuffer_lib_name flatbuffers_shared)
else()
  set(_flatbuffer_lib_name flatbuffers)
endif()

mindspore_add_pkg(
  Flatbuffers
  VER 2.0.0
  LIBS ${_flatbuffer_lib_name}
  EXE flatc
  URL ${REQ_URL}
  MD5 ${MD5}
  DIR ${FLATBUFFER_DIR}
  CMAKE_OPTION ${CMAKE_OPTION}
  PATCHES ${TOP_DIR}/third_party/patch/flatbuffers/flatbuffers.patch001
  TARGET_ALIAS 3 mindspore::flatbuffers flatbuffers::flatbuffers flatbuffers::flatbuffers_shared
  TARGET_ALIAS mindspore::flatc flatbuffers::flatc)

function(ms_build_flatbuffers source_schema_files source_schema_dirs custom_target_name generated_output_dir)
  set(total_schema_dirs "")
  set(total_generated_files "")
  set(FLATC mindspore::flatc)
  foreach(schema_dir ${source_schema_dirs})
    set(total_schema_dirs -I ${schema_dir} ${total_schema_dirs})
  endforeach()

  foreach(schema IN LISTS ${source_schema_files})
    get_filename_component(filename ${schema} NAME_WE)
    if(NOT ${generated_output_dir} STREQUAL "")
      set(generated_file ${generated_output_dir}/${filename}_generated.h)
      add_custom_command(
        OUTPUT ${generated_file}
        COMMAND ${FLATC} --gen-mutable --reflect-names --gen-object-api -o ${generated_output_dir} ${total_schema_dirs}
                -c -b --reflect-types ${schema}
        DEPENDS ${FLATC} ${schema}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Running C++ flatbuffers compiler on ${schema}"
        VERBATIM)
      list(APPEND total_generated_files ${generated_file})
    endif()
  endforeach()

  add_custom_target(${custom_target_name} ALL DEPENDS ${total_generated_files})

  if(NOT ${generated_output_dir} STREQUAL "")
    include_directories(${generated_output_dir})
    set_property(TARGET ${custom_target_name} PROPERTY GENERATED_OUTPUT_DIR ${generated_output_dir})
  endif()
endfunction()

function(ms_build_flatbuffers_lite source_schema_files source_schema_dirs custom_target_name generated_output_dir
    if_inner)

  set(total_schema_dirs "")
  set(total_generated_files "")
  set(FLATC mindspore::flatc)
  foreach(schema_dir ${source_schema_dirs})
    set(total_schema_dirs -I ${schema_dir} ${total_schema_dirs})
  endforeach()

  foreach(schema IN LISTS ${source_schema_files})
    get_filename_component(filename ${schema} NAME_WE)
    if(NOT ${generated_output_dir} STREQUAL "")
      set(generated_file ${generated_output_dir}/${filename}_generated.h)
      if(if_inner MATCHES "inner")
        add_custom_command(
          OUTPUT ${generated_file}
          COMMAND ${FLATC} --gen-mutable --reflect-names --gen-object-api -o ${generated_output_dir}
                  ${total_schema_dirs} -c -b --reflect-types ${schema}
          DEPENDS ${FLATC} ${schema}
          WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
          COMMENT "Running C++ flatbuffers compiler on ${schema}"
          VERBATIM)
      else()
        add_custom_command(
          OUTPUT ${generated_file}
          COMMAND ${FLATC} -o ${generated_output_dir} ${total_schema_dirs} -c -b ${schema}
          DEPENDS ${FLATC} ${schema}
          WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
          COMMENT "Running C++ flatbuffers compiler on ${schema}"
          VERBATIM)
      endif()
      list(APPEND total_generated_files ${generated_file})
    endif()
  endforeach()

  add_custom_target(${custom_target_name} ALL DEPENDS ${total_generated_files})

  if(NOT ${generated_output_dir} STREQUAL "")
    include_directories(${generated_output_dir})
    set_property(TARGET ${custom_target_name} PROPERTY GENERATED_OUTPUT_DIR ${generated_output_dir})
  endif()
endfunction()
