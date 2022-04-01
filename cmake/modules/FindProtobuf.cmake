# ==============================================================================
#
# Copyright 2022 <Huawei Technologies Co., Ltd>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ==============================================================================

#[=======================================================================[.rst:
FindProtobuf
---------

Find Protobuf include dirs and libraries

Use this module by invoking :command:`find_package` with the form:

.. code-block:: cmake

  find_package(Protobuf
    [version] [EXACT]      # Minimum or EXACT version e.g. 2020.03
    [REQUIRED]             # Fail with error if Protobuf is not found
    [COMPONENTS <libs>...] # Protobuf libraries by their canonical name
    )

This module finds headers and requested component libraries OR a CMake package configuration file provided by a
"Protobuf CMake" build.  For the latter case skip to the :ref:`Protobuf CMake` section below.

Result Variables
^^^^^^^^^^^^^^^^

This module defines the following variables:

``Protobuf_FOUND``
  True if headers and requested libraries were found.

``Protobuf_INCLUDE_DIRS``
  Protobuf include directories.

``Protobuf_LIBRARY_DIRS``
  Link directories for Protobuf libraries.

``Protobuf_LIBRARIES``
  Protobuf component libraries to be linked.

``Protobuf_<COMPONENT>_FOUND``
  True if component ``<COMPONENT>`` was found (``<COMPONENT>`` name is upper-case).

``Protobuf_<COMPONENT>_LIBRARY``
  Libraries to link for component ``<COMPONENT>`` (may include :command:`target_link_libraries` debug/optimized
  keywords).

``Protobuf_VERSION``
  Protobuf version number in ``X.Y`` format.

``Protobuf_VERSION_MAJOR``
  Protobuf major version number (``X`` in ``X.Y``).

``Protobuf_VERSION_MINOR``
  Protobuf minor version number (``Y`` in ``X.Y``).

Cache variables
^^^^^^^^^^^^^^^

Search results are saved persistently in CMake cache entries:

``Protobuf_INCLUDE_DIR``
  Directory containing Protobuf headers.

``Protobuf_LIBRARY_DIR_RELEASE``
  Directory containing release Protobuf libraries.

``Protobuf_LIBRARY_DIR_DEBUG``
  Directory containing debug Protobuf libraries.

``Protobuf_<COMPONENT>_LIBRARY_DEBUG``
  Component ``<COMPONENT>`` library debug variant.

``Protobuf_<COMPONENT>_LIBRARY_RELEASE``
  Component ``<COMPONENT>`` library release variant.

Hints
^^^^^

This module reads hints about search locations from variables:

``Protobuf_ROOT``, ``ProtobufROOT``
  Preferred installation prefix.

``Protobuf_INCLUDEDIR``
  Preferred include directory e.g. ``<prefix>/include``.

``Protobuf_LIBRARYDIR``
  Preferred library directory e.g. ``<prefix>/lib``.

``Protobuf_SRC_ROOT_FOLDER``
  When compiling with MSVC, if this variable is set the protobuf-default VS project build locations (vsprojects/Debug
  and vsprojects/Release or vsprojects/x64/Debug and vsprojects/x64/Release) will be searched for libraries and
  binaries.

``Protobuf_NO_SYSTEM_PATHS``
  Set to ``ON`` to disable searching in locations not specified by these hint variables. Default is ``OFF``.

Users may set these hints or results as ``CACHE`` entries.  Projects should not read these entries directly but
instead use the above result variables.  Note that some hint names start in upper-case ``Protobuf``.  One may specify
these as environment variables if they are not specified as CMake variables or cache entries.

This module first searches for the Protobuf header files using the above hint variables (excluding
``Protobuf_LIBRARYDIR``) and saves the result in ``Protobuf_INCLUDE_DIR``.  Then it searches for requested component
libraries using the above hints (excluding ``Protobuf_INCLUDEDIR``), "lib" directories near ``Protobuf_INCLUDE_DIR``,
and the library name configuration settings below.  It saves the library directories in ``Protobuf_LIBRARY_DIR_DEBUG``
and ``Protobuf_LIBRARY_DIR_RELEASE`` and individual library locations in ``Protobuf_<COMPONENT>_LIBRARY_DEBUG`` and
``Protobuf_<COMPONENT>_LIBRARY_RELEASE``.  When one changes settings used by previous searches in the same build tree
(excluding environment variables) this module discards previous search results affected by the changes and searches
again.

Imported Targets
^^^^^^^^^^^^^^^^

This module defines the following :prop_tgt:`IMPORTED` targets:

``Protobuf::<component>``
  Target for specific component dependency (shared or static library); ``<component>`` name is lower-case.

It is important to note that the imported targets behave differently than variables created by this module: multiple
calls to :command:`find_package(Protobuf)` in the same directory or sub-directories with different options
(e.g. static or shared) will not override the values of the targets created by the first call.

Other Variables
^^^^^^^^^^^^^^^

Protobuf libraries come in many variants encoded in their file name.  Users or projects may tell this module which
variant to find by setting variables:

``Protobuf_FIND_RELEASE_ONLY``
  Set to ``ON`` or ``OFF`` to specify whether to restrict the search to release libraries only.  Default is ``OFF``.

``Protobuf_USE_DEBUG_LIBS``
  Set to ``ON`` or ``OFF`` to specify whether to search and use the debug libraries.  Default is ``ON`` (except when
  Protobuf_FIND_RELEASE_ONLY is ``ON``).

``Protobuf_USE_RELEASE_LIBS``
  Set to ``ON`` or ``OFF`` to specify whether to search and use the release libraries.  Default is ``ON``.

Other variables one may set to control this module are:

``Protobuf_DEBUG``
  Set to ``ON`` to enable debug output from ``FindProtobuf``.  Please enable this before filing any bug report.

``Protobuf_LIBRARY_DIR``
  Default value for ``Protobuf_LIBRARY_DIR_RELEASE`` and ``Protobuf_LIBRARY_DIR_DEBUG``.


Examples
^^^^^^^^

.. code-block:: cmake

  find_package(Protobuf REQUIRED)
  include_directories(${Protobuf_INCLUDE_DIRS})
  include_directories(${CMAKE_CURRENT_BINARY_DIR})
  protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS foo.proto)
  protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS EXPORT_MACRO DLL_EXPORT foo.proto)
  protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS DESCRIPTORS PROTO_DESCS foo.proto)
  protobuf_generate_python(PROTO_PY foo.proto)
  add_executable(bar bar.cc ${PROTO_SRCS} ${PROTO_HDRS})
  target_link_libraries(bar ${Protobuf_LIBRARIES})

.. note::
  The ``protobuf_generate_cpp`` and ``protobuf_generate_python``
  functions and :command:`add_executable` or :command:`add_library`
  calls only work properly within the same directory.

.. command:: protobuf_generate_cpp

  Add custom commands to process ``.proto`` files to C++::

    protobuf_generate_cpp(<SRCS> <HDRS>
        [DESCRIPTORS <DESC>] [EXPORT_MACRO <MACRO>] [<ARGN>...])

  ``SRCS``
    Variable to define with autogenerated source files
  ``HDRS``
    Variable to define with autogenerated header files
  ``DESCRIPTORS``
    .. versionadded:: 3.10
      Variable to define with autogenerated descriptor files, if requested.
  ``EXPORT_MACRO``
    is a macro which should expand to ``__declspec(dllexport)`` or
    ``__declspec(dllimport)`` depending on what is being compiled.
  ``ARGN``
    ``.proto`` files

.. command:: protobuf_generate_python

  Add custom commands to process ``.proto`` files to Python::

    protobuf_generate_python(<PY> [<ARGN>...])

  ``PY``
    Variable to define with autogenerated Python files
  ``ARGN``
    ``.proto`` files

.. _`Protobuf CMake`:

Protobuf CMake
^^^^^^^^^^^^^^

If Protobuf was built using CMake, it provides a package configuration file for use with find_package's config mode.
This module looks for the package configuration file called ``ProtobufConfig.cmake`` and stores the result in
``CACHE`` entry ``Protobuf_DIR``.  If found, the package configuration file is loaded and this module returns with no
further action.  See documentation of the Protobuf CMake package configuration for details on what it provides.

Set ``Protobuf_NO_CMAKE`` to ``ON``, to disable the search for the package using the CONFIG method.

.. _`Protobuf pkg-config`:

Protobuf Pkg-Config
^^^^^^^^^^^^^^^^^^^

If Protobuf was installed with its pkg-config files, this module may attempt to look for Protobuf by relying on
pkg-config.  If the components are found using this method, this module returns with no further action.

Set ``Protobuf_NO_PKGCONFIG`` to ``ON``, to disable the search for the package using the pkg-config method.

#]=======================================================================]

# cmake-lint: disable=C0103

include(_find_utils_begin)

set(_pkg Protobuf)
string(TOLOWER ${_pkg} _pkg_low)
set(${_pkg}_NAMESPACE ${_pkg_low})
set(${_pkg}_INCLUDE_FILE service.h)
set(${_pkg}_INCLUDE_PATH_SUFFIXES include/google/protobuf/ google/protobuf/)
set(${_pkg}_INCLUDE_DIR_UP_INDEX 2)
set(${_pkg}_DEFAULT_COMPONENTS libprotobuf libprotobuf-lite libprotoc protoc)
set(${_pkg}_libprotobuf_NAMES protobuf)
set(${_pkg}_libprotobuf-lite_NAMES protobuf-lite)
set(${_pkg}_libprotoc_NAMES protoc)
set(${_pkg}_protoc_NAMES protoc)
set(${_pkg}_protoc_TYPE EXECUTABLE)

if(WIN32)
  if(MSVC)
    # Google's provided vcproj files generate libraries with a "lib" prefix on Windows
    set(${_pkg}_FIND_LIBRARY_PREFIXES "lib" "")

    find_path(Protobuf_SRC_ROOT_FOLDER protobuf.pc.in)

    if(NOT "${Protobuf_SRC_ROOT_FOLDER}" STREQUAL "")
      if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_PROTOBUF_ARCH_DIR x64/)
      endif()

      list(APPEND ${_pkg}_LIB_SYSTEM_PATHS_DEBUG "${Protobuf_SRC_ROOT_FOLDER}/vsprojects/${_PROTOBUF_ARCH_DIR}Debug")
      list(APPEND ${_pkg}_LIB_SYSTEM_PATHS_RELEASE
        "${Protobuf_SRC_ROOT_FOLDER}/vsprojects/${_PROTOBUF_ARCH_DIR}Release")
    endif()
  endif()
elseif(APPLE)
  set(_homebrew_path "/usr/local/opt/protobuf")
  to_cmake_path(_homebrew_path)
  list(APPEND ${_pkg}_INC_SYSTEM_PATHS "${_homebrew_path}")
  list(APPEND ${_pkg}_LIB_SYSTEM_PATHS "${_homebrew_path}")
  unset(_homebrew_path)
endif()

if(UNIX)
  find_package(Threads QUIET)
  if(TARGET Threads::Threads)
    set(${_pkg}_libprotobuf_EXTERNAL_DEPENDENCIES Threads::Threads)
    set(${_pkg}_libprotobuf-lite_EXTERNAL_DEPENDENCIES Threads::Threads)
    set(${_pkg}_libprotoc_EXTERNAL_DEPENDENCIES Threads::Threads)
  endif()
elseif(MSVC)

  if(NOT ${_pkg}_USE_STATIC_LIBS)
    set(${_pkg}_libprotobuf_TARGET_DEFINITIONS "PROTOBUF_USE_DLLS")
    set(${_pkg}_libprotobuf-lite_TARGET_DEFINITIONS "PROTOBUF_USE_DLLS")
    set(${_pkg}_libprotoc_TARGET_DEFINITIONS "PROTOBUF_USE_DLLS")
  endif()
endif()

# By default have PROTOBUF_GENERATE_CPP macro pass -I to protoc for each directory where a proto file is referenced.
if(NOT DEFINED PROTOBUF_GENERATE_CPP_APPEND_PATH)
  set(PROTOBUF_GENERATE_CPP_APPEND_PATH TRUE)
endif()

# Backwards compatibility Define camel case versions of input variables
foreach(
  UPPER
  PROTOBUF_SRC_ROOT_FOLDER
  PROTOBUF_IMPORT_DIRS
  PROTOBUF_DEBUG
  PROTOBUF_LIBRARY
  PROTOBUF_PROTOC_LIBRARY
  PROTOBUF_INCLUDE_DIR
  PROTOBUF_PROTOC_EXECUTABLE
  PROTOBUF_LIBRARY_DEBUG
  PROTOBUF_PROTOC_LIBRARY_DEBUG
  PROTOBUF_LITE_LIBRARY
  PROTOBUF_LITE_LIBRARY_DEBUG)
  if(DEFINED ${UPPER})
    string(REPLACE "PROTOBUF_" "Protobuf_" Camel ${UPPER})
    if(NOT DEFINED ${Camel})
      set(${Camel} ${${UPPER}})
    endif()
  endif()
endforeach()

# ==============================================================================

function(Protobuf_version_function include_dir)
  find_file(
    _protobuf_common_h common.h
    PATHS ${include_dir}/google/protobuf/stubs
    NO_DEFAULT_PATH)

  if(_protobuf_common_h)
    file(STRINGS ${_protobuf_common_h} _protobuf_common_h_contents REGEX "#define[ \t]+GOOGLE_PROTOBUF_VERSION[ \t]+")
    if(_protobuf_common_h_contents MATCHES "#define[ \t]+GOOGLE_PROTOBUF_VERSION[ \t]+([0-9]+)")
      set(Protobuf_LIB_VERSION "${CMAKE_MATCH_1}")
    endif()
    math(EXPR ${_pkg}_VERSION_MAJOR "${Protobuf_LIB_VERSION} / 1000000")
    math(EXPR ${_pkg}_VERSION_MINOR "${Protobuf_LIB_VERSION} / 1000 % 1000")
    math(EXPR ${_pkg}_VERSION_PATCH "${Protobuf_LIB_VERSION} % 1000")
    set(${_pkg}_VERSION "${${_pkg}_VERSION_MAJOR}.${${_pkg}_VERSION_MINOR}.${${_pkg}_VERSION_PATCH}")
  else()
    message(WARNING "Unable to determine Protobuf's version since google/protobuf/stubs/common.h file cannot be found!")
    set(${_pkg}_VERSION_MAJOR 99)
    set(${_pkg}_VERSION_MINOR 99)
    set(${_pkg}_VERSION_PATCH 99)
  endif()

  set(${_pkg}_VERSION_MAJOR
      ${${_pkg}_VERSION_MAJOR}
      PARENT_SCOPE)
  set(${_pkg}_VERSION_MINOR
      ${${_pkg}_VERSION_MINOR}
      PARENT_SCOPE)
  set(${_pkg}_VERSION_PATCH
      ${${_pkg}_VERSION_PATCH}
      PARENT_SCOPE)
  set(${_pkg}_VERSION
      ${${_pkg}_VERSION}
      PARENT_SCOPE)
endfunction()

# Update PROTOBUF library search directories with pre-built paths
function(Protobuf_update_library_search_dirs_with_prebuilt_paths componentlibvar basedir)
  if("x${CMAKE_CXX_COMPILER_ID}" STREQUAL "xMSVC")
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
      set(_protobuf_arch_dir x64/)
    endif()

    list(APPEND ${componentlibvar} ${basedir}/lib)
    list(APPEND ${componentlibvar} ${basedir}/bin)
  elseif(UNIX)
    list(APPEND ${componentlibvar} ${basedir}/lib64)
    list(APPEND ${componentlibvar} ${basedir}/lib)
    list(APPEND ${componentlibvar} ${basedir}/lib/x86_64-linux-gnu)
  endif()

  set(${componentlibvar}
      ${${componentlibvar}}
      PARENT_SCOPE)
endfunction()

function(Protobuf_post_process pkg_name)
  if(EXISTS "${pkg_name}_PROTOC_EXECUTABLE")
    # Check Protobuf compiler version to be aligned with libraries version
    execute_process(COMMAND ${${pkg_name}_PROTOC_EXECUTABLE} --version
                    OUTPUT_VARIABLE _protobuf_protoc_executable_version)

    if("${_protobuf_protoc_executable_version}" MATCHES "libprotoc ([0-9.]+)")
      set(_protobuf_version "${CMAKE_MATCH_1}")
    endif()

    _debug_print("${CMAKE_CURRENT_LIST_FILE}" "${CMAKE_CURRENT_LIST_LINE}"
      "Protoc executable reveals version ${_protobuf_version}")

    if(NOT "${_protobuf_version}" VERSION_EQUAL "${${_pkg}_VERSION}")
      message(WARNING "Protobuf compiler version ${_protobuf_version}"
                      " doesn't match library version ${${_pkg}_VERSION}")
    endif()
  endif()
endfunction()

include(_find_utils_end)

# ==============================================================================
# The functions below are directly copied from FindProtobuf.cmake for CMake 3.22

function(protobuf_generate)
  set(_options APPEND_PATH DESCRIPTORS)
  set(_singleargs LANGUAGE OUT_VAR EXPORT_MACRO PROTOC_OUT_DIR PLUGIN)
  if(COMMAND target_sources)
    list(APPEND _singleargs TARGET)
  endif()
  set(_multiargs PROTOS IMPORT_DIRS GENERATE_EXTENSIONS)

  cmake_parse_arguments(protobuf_generate "${_options}" "${_singleargs}" "${_multiargs}" "${ARGN}")

  if(NOT protobuf_generate_PROTOS AND NOT protobuf_generate_TARGET)
    message(SEND_ERROR "Error: protobuf_generate called without any targets or source files")
    return()
  endif()

  if(NOT protobuf_generate_OUT_VAR AND NOT protobuf_generate_TARGET)
    message(SEND_ERROR "Error: protobuf_generate called without a target or output variable")
    return()
  endif()

  if(NOT protobuf_generate_LANGUAGE)
    set(protobuf_generate_LANGUAGE cpp)
  endif()
  string(TOLOWER ${protobuf_generate_LANGUAGE} protobuf_generate_LANGUAGE)

  if(NOT protobuf_generate_PROTOC_OUT_DIR)
    set(protobuf_generate_PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
  endif()

  if(protobuf_generate_EXPORT_MACRO AND protobuf_generate_LANGUAGE STREQUAL cpp)
    set(_dll_export_decl "dllexport_decl=${protobuf_generate_EXPORT_MACRO}:")
  endif()

  if(protobuf_generate_PLUGIN)
    set(_plugin "--plugin=${protobuf_generate_PLUGIN}")
  endif()

  if(NOT protobuf_generate_GENERATE_EXTENSIONS)
    if(protobuf_generate_LANGUAGE STREQUAL cpp)
      set(protobuf_generate_GENERATE_EXTENSIONS .pb.h .pb.cc)
    elseif(protobuf_generate_LANGUAGE STREQUAL python)
      set(protobuf_generate_GENERATE_EXTENSIONS _pb2.py)
    else()
      message(
        SEND_ERROR
          "Error: protobuf_generate given unknown Language ${LANGUAGE}, please provide a value for GENERATE_EXTENSIONS")
      return()
    endif()
  endif()

  if(protobuf_generate_TARGET)
    get_target_property(_source_list ${protobuf_generate_TARGET} SOURCES)
    foreach(_file ${_source_list})
      if(_file MATCHES "proto$")
        list(APPEND protobuf_generate_PROTOS ${_file})
      endif()
    endforeach()
  endif()

  if(NOT protobuf_generate_PROTOS)
    message(SEND_ERROR "Error: protobuf_generate could not find any .proto files")
    return()
  endif()

  if(protobuf_generate_APPEND_PATH)
    # Create an include path for each file specified
    foreach(_file ${protobuf_generate_PROTOS})
      get_filename_component(_abs_file ${_file} ABSOLUTE)
      get_filename_component(_abs_path ${_abs_file} PATH)
      list(FIND _protobuf_include_path ${_abs_path} _contains_already)
      if(${_contains_already} EQUAL -1)
        list(APPEND _protobuf_include_path -I ${_abs_path})
      endif()
    endforeach()
  else()
    set(_protobuf_include_path -I ${CMAKE_CURRENT_SOURCE_DIR})
  endif()

  foreach(DIR ${protobuf_generate_IMPORT_DIRS})
    get_filename_component(ABS_PATH ${DIR} ABSOLUTE)
    list(FIND _protobuf_include_path ${ABS_PATH} _contains_already)
    if(${_contains_already} EQUAL -1)
      list(APPEND _protobuf_include_path -I ${ABS_PATH})
    endif()
  endforeach()

  set(_generated_srcs_all)
  foreach(_proto ${protobuf_generate_PROTOS})
    get_filename_component(_abs_file ${_proto} ABSOLUTE)
    get_filename_component(_abs_dir ${_abs_file} DIRECTORY)
    get_filename_component(_basename ${_proto} NAME_WLE)
    file(RELATIVE_PATH _rel_dir ${CMAKE_CURRENT_SOURCE_DIR} ${_abs_dir})

    set(_possible_rel_dir)
    if(NOT protobuf_generate_APPEND_PATH)
      set(_possible_rel_dir ${_rel_dir}/)
    endif()

    set(_generated_srcs)
    foreach(_ext ${protobuf_generate_GENERATE_EXTENSIONS})
      list(APPEND _generated_srcs "${protobuf_generate_PROTOC_OUT_DIR}/${_possible_rel_dir}${_basename}${_ext}")
    endforeach()

    if(protobuf_generate_DESCRIPTORS AND protobuf_generate_LANGUAGE STREQUAL cpp)
      set(_descriptor_file "${CMAKE_CURRENT_BINARY_DIR}/${_basename}.desc")
      set(_dll_desc_out "--descriptor_set_out=${_descriptor_file}")
      list(APPEND _generated_srcs ${_descriptor_file})
    endif()
    list(APPEND _generated_srcs_all ${_generated_srcs})

    add_custom_command(
      OUTPUT ${_generated_srcs}
      COMMAND
        protobuf::protoc ARGS --${protobuf_generate_LANGUAGE}_out ${_dll_export_decl}${protobuf_generate_PROTOC_OUT_DIR}
        ${_plugin} ${_dll_desc_out} ${_protobuf_include_path} ${_abs_file}
      DEPENDS ${_abs_file} protobuf::protoc
      COMMENT "Running ${protobuf_generate_LANGUAGE} protocol buffer compiler on ${_proto}"
      VERBATIM)
  endforeach()

  set_source_files_properties(${_generated_srcs_all} PROPERTIES GENERATED TRUE)
  if(protobuf_generate_OUT_VAR)
    set(${protobuf_generate_OUT_VAR}
        ${_generated_srcs_all}
        PARENT_SCOPE)
  endif()
  if(protobuf_generate_TARGET)
    target_sources(${protobuf_generate_TARGET} PRIVATE ${_generated_srcs_all})
  endif()
endfunction()

function(PROTOBUF_GENERATE_CPP SRCS HDRS)
  cmake_parse_arguments(protobuf_generate_cpp "" "EXPORT_MACRO;DESCRIPTORS" "" ${ARGN})

  set(_proto_files "${protobuf_generate_cpp_UNPARSED_ARGUMENTS}")
  if(NOT _proto_files)
    message(SEND_ERROR "Error: PROTOBUF_GENERATE_CPP() called without any proto files")
    return()
  endif()

  if(PROTOBUF_GENERATE_CPP_APPEND_PATH)
    set(_append_arg APPEND_PATH)
  endif()

  if(protobuf_generate_cpp_DESCRIPTORS)
    set(_descriptors DESCRIPTORS)
  endif()

  if(DEFINED PROTOBUF_IMPORT_DIRS AND NOT DEFINED Protobuf_IMPORT_DIRS)
    set(Protobuf_IMPORT_DIRS "${PROTOBUF_IMPORT_DIRS}")
  endif()

  if(DEFINED Protobuf_IMPORT_DIRS)
    set(_import_arg IMPORT_DIRS ${Protobuf_IMPORT_DIRS})
  endif()

  set(_outvar)
  protobuf_generate(
    ${_append_arg}
    ${_descriptors}
    LANGUAGE
    cpp
    EXPORT_MACRO
    ${protobuf_generate_cpp_EXPORT_MACRO}
    OUT_VAR
    _outvar
    ${_import_arg}
    PROTOS
    ${_proto_files})

  set(${SRCS})
  set(${HDRS})
  if(protobuf_generate_cpp_DESCRIPTORS)
    set(${protobuf_generate_cpp_DESCRIPTORS})
  endif()

  foreach(_file ${_outvar})
    if(_file MATCHES "cc$")
      list(APPEND ${SRCS} ${_file})
    elseif(_file MATCHES "desc$")
      list(APPEND ${protobuf_generate_cpp_DESCRIPTORS} ${_file})
    else()
      list(APPEND ${HDRS} ${_file})
    endif()
  endforeach()
  set(${SRCS}
      ${${SRCS}}
      PARENT_SCOPE)
  set(${HDRS}
      ${${HDRS}}
      PARENT_SCOPE)
  if(protobuf_generate_cpp_DESCRIPTORS)
    set(${protobuf_generate_cpp_DESCRIPTORS}
        "${${protobuf_generate_cpp_DESCRIPTORS}}"
        PARENT_SCOPE)
  endif()
endfunction()

function(PROTOBUF_GENERATE_PYTHON SRCS)
  if(NOT ARGN)
    message(SEND_ERROR "Error: PROTOBUF_GENERATE_PYTHON() called without any proto files")
    return()
  endif()

  if(PROTOBUF_GENERATE_CPP_APPEND_PATH)
    set(_append_arg APPEND_PATH)
  endif()

  if(DEFINED PROTOBUF_IMPORT_DIRS AND NOT DEFINED Protobuf_IMPORT_DIRS)
    set(Protobuf_IMPORT_DIRS "${PROTOBUF_IMPORT_DIRS}")
  endif()

  if(DEFINED Protobuf_IMPORT_DIRS)
    set(_import_arg IMPORT_DIRS ${Protobuf_IMPORT_DIRS})
  endif()

  set(_outvar)
  protobuf_generate(
    ${_append_arg}
    LANGUAGE
    python
    OUT_VAR
    _outvar
    ${_import_arg}
    PROTOS
    ${ARGN})
  set(${SRCS}
      ${_outvar}
      PARENT_SCOPE)
endfunction()

# ==============================================================================
