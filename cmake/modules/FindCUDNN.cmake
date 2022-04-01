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
FindCUDNN
---------

Find CUDNN include dirs and libraries

Use this module by invoking :command:`find_package` with the form:

.. code-block:: cmake

  find_package(CUDNN
    [version] [EXACT]      # Minimum or EXACT version e.g. 2020.03
    [REQUIRED]             # Fail with error if CUDNN is not found
    [COMPONENTS <libs>...] # CUDNN libraries by their canonical name
    )

This module finds headers and requested component libraries OR a CMake package configuration file provided by a "CUDNN
CMake" build.  For the latter case skip to the :ref:`CUDNN CMake` section below.

Result Variables
^^^^^^^^^^^^^^^^

This module defines the following variables:

``CUDNN_FOUND``
  True if headers and requested libraries were found.

``CUDNN_INCLUDE_DIRS``
  CUDNN include directories.

``CUDNN_LIBRARY_DIRS``
  Link directories for CUDNN libraries.

``CUDNN_LIBRARIES``
  CUDNN component libraries to be linked.

``CUDNN_<COMPONENT>_FOUND``
  True if component ``<COMPONENT>`` was found (``<COMPONENT>`` name is upper-case).

``CUDNN_<COMPONENT>_LIBRARY``
  Libraries to link for component ``<COMPONENT>`` (may include :command:`target_link_libraries` debug/optimized
  keywords).

``CUDNN_VERSION``
  CUDNN version number in ``X.Y`` format.

``CUDNN_VERSION_MAJOR``
  CUDNN major version number (``X`` in ``X.Y``).

``CUDNN_VERSION_MINOR``
  CUDNN minor version number (``Y`` in ``X.Y``).

Cache variables
^^^^^^^^^^^^^^^

Search results are saved persistently in CMake cache entries:

``CUDNN_INCLUDE_DIR``
  Directory containing CUDNN headers.

``CUDNN_LIBRARY_DIR_RELEASE``
  Directory containing release CUDNN libraries.

``CUDNN_LIBRARY_DIR_DEBUG``
  Directory containing debug CUDNN libraries.

``CUDNN_<COMPONENT>_LIBRARY_DEBUG``
  Component ``<COMPONENT>`` library debug variant.

``CUDNN_<COMPONENT>_LIBRARY_RELEASE``
  Component ``<COMPONENT>`` library release variant.

Hints
^^^^^

This module reads hints about search locations from variables:

``CUDNN_ROOT``, ``CUDNNROOT``
  Preferred installation prefix.

``CUDNN_INCLUDEDIR``
  Preferred include directory e.g. ``<prefix>/include``.

``CUDNN_LIBRARYDIR``
  Preferred library directory e.g. ``<prefix>/lib``.

``CUDNN_NO_SYSTEM_PATHS``
  Set to ``ON`` to disable searching in locations not specified by these hint variables. Default is ``OFF``.

Users may set these hints or results as ``CACHE`` entries.  Projects should not read these entries directly but
instead use the above result variables.  Note that some hint names start in upper-case ``CUDNN``.  One may specify these
as environment variables if they are not specified as CMake variables or cache entries.

This module first searches for the CUDNN header files using the above hint variables (excluding ``CUDNN_LIBRARYDIR``)
and saves the result in ``CUDNN_INCLUDE_DIR``.  Then it searches for requested component libraries using the above
hints(excluding ``CUDNN_INCLUDEDIR``), "lib" directories near ``CUDNN_INCLUDE_DIR``, and the library name
configuration settings below.  It saves the library directories in ``CUDNN_LIBRARY_DIR_DEBUG`` and
``CUDNN_LIBRARY_DIR_RELEASE`` and individual library locations in ``CUDNN_<COMPONENT>_LIBRARY_DEBUG`` and
``CUDNN_<COMPONENT>_LIBRARY_RELEASE``.  When one changes settings used by previous searches in the same build tree
(excluding environment variables) this module discards previous search results affected by the changes and searches
again.

Imported Targets
^^^^^^^^^^^^^^^^

This module defines the following :prop_tgt:`IMPORTED` targets:

``CUDNN::<component>``
  Target for specific component dependency (shared or static library); ``<component>`` name is lower-case.

It is important to note that the imported targets behave differently than variables created by this module: multiple
calls to :command:`find_package(CUDNN)` in the same directory or sub-directories with different options (e.g. static or
shared) will not override the values of the targets created by the first call.

Other Variables
^^^^^^^^^^^^^^^

CUDNN libraries come in many variants encoded in their file name.  Users or projects may tell this module which variant
to find by setting variables:

``CUDNN_FIND_RELEASE_ONLY``
  Set to ``ON`` or ``OFF`` to specify whether to restrict the search to release libraries only.  Default is ``OFF``.

``CUDNN_USE_DEBUG_LIBS``
  Set to ``ON`` or ``OFF`` to specify whether to search and use the debug libraries.  Default is ``ON`` (except when
  CUDNN_FIND_RELEASE_ONLY is ``ON``).

``CUDNN_USE_RELEASE_LIBS``
  Set to ``ON`` or ``OFF`` to specify whether to search and use the release libraries.  Default is ``ON``.

Other variables one may set to control this module are:

``CUDNN_DEBUG``
  Set to ``ON`` to enable debug output from ``FindCUDNN``.  Please enable this before filing any bug report.

``CUDNN_LIBRARY_DIR``
  Default value for ``CUDNN_LIBRARY_DIR_RELEASE`` and ``CUDNN_LIBRARY_DIR_DEBUG``.


Examples
^^^^^^^^

Find CUDNN headers only:

.. code-block:: cmake

  find_package(CUDNN 2.0.0)
  if(CUDNN_FOUND)
    include_directories(${CUDNN_INCLUDE_DIRS})
    add_executable(foo foo.cc)
    target_link_libraries(foo PUBLIC CUDNN::CUDNN)
  endif()

Find CUDNN libraries and use imported targets:

.. code-block:: cmake

  find_package(CUDNN 2.0.0 REQUIRED COMPONENTS CUDNN)
  add_executable(foo foo.cc)
  target_link_libraries(foo PUBLIC CUDNN::CUDNN)

Find CUDNN headers and some *static* (release only) libraries:

.. code-block:: cmake

  set(CUDNN_USE_DEBUG_LIBS        OFF)  # ignore debug libs and
  set(CUDNN_USE_RELEASE_LIBS       ON)  # only find release libs
  find_package(CUDNN 2.0.0 COMPONENTS CUDNN)
  if(CUDNN_FOUND)
    add_executable(foo foo.cc)
    target_link_libraries(foo PUBLIC CUDNN::CUDNN)
  endif()

.. _`CUDNN CMake`:

CUDNN CMake
^^^^^^^^^^^

If CUDNN was built using CMake, it provides a package configuration file for use with find_package's config mode.
This module looks for the package configuration file called ``CUDNNConfig.cmake`` and stores the result in ``CACHE``
entry ``CUDNN_DIR``.  If found, the package configuration file is loaded and this module returns with no further action.
See documentation of the CUDNN CMake package configuration for details on what it provides.

Set ``CUDNN_NO_CMAKE`` to ``ON``, to disable the search for the package using the CONFIG method.

.. _`CUDNN pkg-config`:

CUDNN CMake
^^^^^^^^^^^

If CUDNN was installed with its pkg-config files, this module may attempt to look for CUDNN by relying on pkg-config.
If the components are found using this method, this module returns with no further action.

Set ``CUDNN_NO_PKGCONFIG`` to ``ON``, to disable the search for the package using the pkg-config method.

#]=======================================================================]

# cmake-lint: disable=C0103

include(_find_utils_begin)

set(_pkg CUDNN)
string(TOLOWER ${_pkg} _pkg_low)
set(${_pkg}_INCLUDE_FILE cudnn.h)
set(${_pkg}_INCLUDE_PATH_SUFFIXES include include/${_pkg_low} ${_pkg_low})
set(${_pkg}_DEFAULT_COMPONENTS cudnn)
set(${_pkg}_cudnn_NAMES cudnn)

if(DEFINED ENV{CUDNN_HOME} AND NOT "$ENV{CUDNN_HOME}" STREQUAL "")
  list(APPEND system_specific_paths "$ENV{CUDNN_HOME}")
endif()

if(WIN32)
  list(APPEND ${_pkg}_INCLUDE_PATH_SUFFIXES cuda/include cuda)
elseif(APPLE)

endif()

if(system_specific_paths)
  set(${_pkg}_INC_SYSTEM_PATHS)
  set(${_pkg}_LIB_SYSTEM_PATHS)
  foreach(_path ${system_specific_paths})
    to_cmake_path(_path)
    list(APPEND ${_pkg}_INC_SYSTEM_PATHS "${_path}")
    list(APPEND ${_pkg}_LIB_SYSTEM_PATHS "${_path}")
  endforeach()
endif()

function(CUDNN_version_function include_dir)
  find_file(
    _cudnn_version_h cudnn_version.h
    PATHS ${include_dir}
    NO_DEFAULT_PATH)

  if(_cudnn_version_h)
    file(STRINGS "${_cudnn_version_h}" cudnn_version_str REGEX "^#define[\t ]+CUDNN[a-zA-Z0-9_]+[\t ]+[0-9 ]+$")
    if("${cudnn_version_str}" MATCHES ".*#define[ \t]+CUDNN_MAJOR[ \t]+([0-9]+).*")
      set(${_pkg}_VERSION_MAJOR ${CMAKE_MATCH_1})
    endif()
    if("${cudnn_version_str}" MATCHES ".*#define[ \t]+CUDNN_MINOR[ \t]+([0-9]+).*")
      set(${_pkg}_VERSION_MINOR ${CMAKE_MATCH_1})
    endif()
    if("${cudnn_version_str}" MATCHES ".*#define[ \t]+CUDNN_PATCH[a-zA-Z]*[ \t]+([0-9]+).*")
      set(${_pkg}_VERSION_PATCH ${CMAKE_MATCH_1})
    endif()
    set(${_pkg}_VERSION "${${_pkg}_VERSION_MAJOR}.${${_pkg}_VERSION_MINOR}.${${_pkg}_VERSION_PATCH}")
  else()
    message(WARNING "Unable to determine CUDNN's version since cudnn_version.h file cannot be found!")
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

function(CUDNN_update_library_search_dirs_with_prebuilt_paths componentlibvar basedir)
  if(MSVC)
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

include(_find_utils_end)

# ==============================================================================
