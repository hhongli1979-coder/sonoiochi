# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""compile custom kernel with ninja"""

from typing import List, Optional, Union
import importlib
import importlib.abc
import os
import shlex
import subprocess
import sys
import sysconfig
import collections
from mindspore._c_expression import _MsTensor, BaseTensor
from mindspore.common.api import _pynative_executor
from mindspore.common._stub_tensor import StubTensor


def _get_default_build_root() -> str:
    """get default build root"""
    return os.path.realpath("./kernel_meta")


def _get_build_directory(name: str, verbose: bool) -> str:
    """get build directory"""
    root_extensions_directory = os.environ.get('MS_COMPILER_CACHE_PATH')
    if root_extensions_directory is None:
        root_extensions_directory = _get_default_build_root()

    if verbose:
        print(f'Using {root_extensions_directory} as MindSpore extensions root...', file=sys.stderr)

    build_directory = os.path.join(root_extensions_directory, name)
    if not os.path.exists(build_directory):
        if verbose:
            print(f'Creating extension directory {build_directory}...', file=sys.stderr)
        # This is like mkdir -p, i.e. will also create parent directories.
        os.makedirs(build_directory, exist_ok=True)

    return build_directory


def load(name,
         sources: Union[str, List[str]],
         extra_cflags=None,
         extra_ldflags=None,
         extra_include_paths=None,
         build_directory=None,
         verbose=False):
    """load module"""
    return _jit_compile(
        name,
        [sources] if isinstance(sources, str) else sources,
        extra_cflags,
        extra_ldflags,
        extra_include_paths,
        build_directory or _get_build_directory(name, verbose),
        verbose)


def update_hash(seed, value):
    """update hash value"""
    # Good old boost::hash_combine
    return seed ^ (hash(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2))


def hash_source_files(hash_value, source_files):
    """hash source files"""
    for filename in source_files:
        with open(filename) as file:
            hash_value = update_hash(hash_value, file.read())
    return hash_value


def hash_build_arguments(hash_value, build_arguments):
    """hash build arguments"""
    for group in build_arguments:
        if group:
            for argument in group:
                hash_value = update_hash(hash_value, argument)
    return hash_value


Entry = collections.namedtuple('Entry', 'version, hash')


class ExtensionVersioner:
    """ExtensionVersioner"""

    def __init__(self):
        self.entries = {}

    def get_version(self, name):
        """get version"""
        entry = self.entries.get(name)
        return None if entry is None else entry.version

    def bump_version_if_changed(self, name, source_files, build_arguments, build_directory):
        """bump version if changed"""
        hash_value = 0
        hash_value = hash_source_files(hash_value, source_files)
        hash_value = hash_build_arguments(hash_value, build_arguments)
        hash_value = update_hash(hash_value, build_directory)

        entry = self.entries.get(name)
        if entry is None:
            self.entries[name] = entry = Entry(0, hash_value)
        elif hash_value != entry.hash:
            self.entries[name] = entry = Entry(entry.version + 1, hash_value)

        return entry.version


JIT_EXTENSION_VERSIONER = ExtensionVersioner()


def _jit_compile(name, sources, extra_cflags, extra_ldflags, extra_include_paths, build_directory, verbose) -> None:
    """jit compile"""
    old_version = JIT_EXTENSION_VERSIONER.get_version(name)
    version = JIT_EXTENSION_VERSIONER.bump_version_if_changed(
        name,
        sources,
        build_arguments=[extra_cflags, extra_ldflags, extra_include_paths],
        build_directory=build_directory
    )
    print(name, "version is: ", version)
    if version > 0:
        if version != old_version and verbose:
            print(f'The input conditions for extension module {name} have changed. ' +
                  f'Bumping to version {version} and re-building as {name}_v{version}...',
                  file=sys.stderr)
        name = f'{name}_v{version}'

    if version != old_version:
        _write_ninja_file_and_build_library(
            name=name,
            sources=sources,
            extra_cflags=extra_cflags or [],
            extra_ldflags=extra_ldflags or [],
            extra_include_paths=extra_include_paths or [],
            build_directory=build_directory,
            verbose=verbose)
    elif verbose:
        print('No modifications detected for re-loaded extension '
              f'module {name}, skipping build step...', file=sys.stderr)

    if verbose:
        print(f'Loading extension module {name}...', file=sys.stderr)

    return _import_module_from_library(name, build_directory)


def _import_module_from_library(module_name, path):
    """import module from library"""
    filepath = os.path.join(path, f"{module_name}.so")
    # https://stackoverflow.com/questions/67631/how-to-import-a-module-given-the-full-path
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_ninja_availability():
    """Raise ``RuntimeError`` if `ninja <https://ninja-build.org/>`_ build system is not available on the system, does nothing otherwise."""
    try:
        subprocess.check_output('ninja --version'.split())
    except Exception:
        raise RuntimeError("Ninja is required to load C++ extensions")


def _get_cxx_compiler():
    """get cxx compiler"""
    return os.environ.get('CXX', 'g++')


def _write_ninja_file_and_build_library(name, sources, extra_cflags, extra_ldflags, extra_include_paths,
                                        build_directory, verbose) -> None:
    """write ninja file and build library"""
    _verify_ninja_availability()

    build_file_path = os.path.join(build_directory, 'build.ninja')
    if verbose:
        print(f'Emitting ninja build file {build_file_path}...', file=sys.stderr)
    # NOTE: Emitting a new ninja build file does not cause re-compilation if
    # the sources did not change, so it's ok to re-emit (and it's fast).
    _write_ninja_file_to_build_library(
        path=build_file_path,
        name=name,
        sources=sources,
        extra_cflags=extra_cflags or [],
        extra_ldflags=extra_ldflags or [],
        extra_include_paths=extra_include_paths or [],
    )

    if verbose:
        print(f'Building extension module {name}...', file=sys.stderr)
    _run_ninja_build(
        build_directory,
        verbose,
        error_prefix=f"Error building extension '{name}'")


def _write_ninja_file_to_build_library(path,
                                       name,
                                       sources,
                                       extra_cflags,
                                       extra_ldflags,
                                       extra_include_paths,
                                       ) -> None:
    """write ninja file to build library"""
    extra_cflags = [flag.strip() for flag in extra_cflags]
    extra_ldflags = [flag.strip() for flag in extra_ldflags]
    extra_include_paths = [flag.strip() for flag in extra_include_paths]

    # Turn into absolute paths so we can emit them into the ninja build
    # file wherever it is.
    user_includes = [os.path.abspath(file) for file in extra_include_paths]

    # include_paths() gives us the location of torch/extension.h
    system_includes = []
    # sysconfig.get_path('include') gives us the location of Python.h
    # Explicitly specify 'posix_prefix' scheme on non-Windows platforms to workaround error on some MacOS
    # installations where default `get_path` points to non-existing `/Library/Python/M.m/include` folder
    python_include_path = sysconfig.get_path('include', scheme='posix_prefix')
    if python_include_path is not None:
        system_includes.append(python_include_path)

    common_cflags = []
    common_cflags.append(f'-DMS_EXTENSION_NAME={name}')
    common_cflags += [f'-I{shlex.quote(include)}' for include in user_includes]
    common_cflags += [f'-isystem {shlex.quote(include)}' for include in system_includes]
    common_cflags += ["-D_GLIBCXX_USE_CXX11_ABI=0"]

    cflags = common_cflags + ['-fPIC', '-std=c++17'] + extra_cflags

    def object_file_path(source_file: str) -> str:
        # '/path/to/file.cpp' -> 'file'
        file_name = os.path.splitext(os.path.basename(source_file))[0]
        target = f'{file_name}.o'
        return target

    objects = [object_file_path(src) for src in sources]
    ldflags = (['-shared']) + extra_ldflags

    library_target = f'{name}.so'

    _write_ninja_file(
        path=path,
        cflags=cflags,
        post_cflags=None,
        sources=sources,
        objects=objects,
        ldflags=ldflags,
        library_target=library_target)


def _write_ninja_file(path, cflags, post_cflags, sources, objects, ldflags, library_target) -> None:
    r"""Write a ninja file that does the desired compiling and linking.

    `path`: Where to write this file
    `cflags`: list of flags to pass to $cxx. Can be None.
    `post_cflags`: list of flags to append to the $cxx invocation. Can be None.
    `sources`: list of paths to source files
    `objects`: list of desired paths to objects, one per source.
    `ldflags`: list of flags to pass to linker. Can be None.
    `library_target`: Name of the output library. Can be None; in that case, we do no linking.
    """
    def sanitize_flags(flags):
        return [flag.strip() for flag in flags] if flags is not None else []

    cflags = sanitize_flags(cflags)
    post_cflags = sanitize_flags(post_cflags)
    ldflags = sanitize_flags(ldflags)

    compiler = _get_cxx_compiler()

    # Version 1.3 is required for the `deps` directive.
    config = ['ninja_required_version = 1.3']
    config.append(f'cxx = {compiler}')

    flags = [f'cflags = {" ".join(cflags)}']
    flags.append(f'post_cflags = {" ".join(post_cflags)}')
    flags.append(f'ldflags = {" ".join(ldflags)}')

    # Turn into absolute paths so we can emit them into the ninja build
    # file wherever it is.
    sources = [os.path.abspath(file) for file in sources]

    # See https://ninja-build.org/build.ninja.html for reference.
    compile_rule = ['rule compile']
    compile_rule.append('  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out $post_cflags')
    compile_rule.append('  depfile = $out.d')
    compile_rule.append('  deps = gcc')

    # Emit one build rule per source to enable incremental build.
    build = []
    for source_file, object_file in zip(sources, objects):
        rule = 'compile'
        source_file = source_file.replace(" ", "$ ")
        object_file = object_file.replace(" ", "$ ")
        build.append(f'build {object_file}: {rule} {source_file}')

    devlink_rule, devlink = [], []

    if library_target is not None:
        link_rule = ['rule link']
        link_rule.append('  command = $cxx $in $ldflags -o $out')
        link = [f'build {library_target}: link {" ".join(objects)}']
        default = [f'default {library_target}']
    else:
        link_rule, link, default = [], [], []

    # 'Blocks' should be separated by newlines, for visual benefit.
    blocks = [config, flags, compile_rule]
    blocks += [devlink_rule, link_rule, build, devlink, link, default]
    content = "\n\n".join("\n".join(b) for b in blocks)
    # Ninja requires a new lines at the end of the .ninja file
    content += "\n"
    _maybe_write(path, content)


def _maybe_write(filename, new_content):
    r'''
    Equivalent to writing the content into the file but will not touch the file
    if it already had the right content (to avoid triggering recompile).
    '''
    if os.path.exists(filename):
        with open(filename) as f:
            content = f.read()

        if content == new_content:
            # The file already contains the right thing!
            return

    with open(filename, 'w') as source_file:
        source_file.write(new_content)


def _get_num_workers(verbose: bool) -> Optional[int]:
    """get num workers"""
    max_jobs = os.environ.get('MAX_JOBS')
    if max_jobs is not None and max_jobs.isdigit():
        if verbose:
            print(f'Using envvar MAX_JOBS ({max_jobs}) as the number of workers...',
                  file=sys.stderr)
        return int(max_jobs)
    if verbose:
        print('Allowing ninja to set a default number of workers... '
              '(overridable by setting the environment variable MAX_JOBS=N)',
              file=sys.stderr)
    return None


def _run_ninja_build(build_directory: str, verbose: bool, error_prefix: str) -> None:
    """run ninja build"""
    command = ['ninja', '-v']
    num_workers = _get_num_workers(verbose)
    if num_workers is not None:
        command.extend(['-j', str(num_workers)])
    env = os.environ.copy()

    try:
        sys.stdout.flush()
        sys.stderr.flush()
        # Warning: don't pass stdout=None to subprocess.run to get output.
        # subprocess.run assumes that sys.__stdout__ has not been modified and
        # attempts to write to it by default.  However, when we call _run_ninja_build
        # from ahead-of-time cpp extensions, the following happens:
        # 1) If the stdout encoding is not utf-8, setuptools detaches __stdout__.
        #    https://github.com/pypa/setuptools/blob/7e97def47723303fafabe48b22168bbc11bb4821/setuptools/dist.py#L1110
        #    (it probably shouldn't do this)
        # 2) subprocess.run (on POSIX, with no stdout override) relies on
        #    __stdout__ not being detached:
        #    https://github.com/python/cpython/blob/c352e6c7446c894b13643f538db312092b351789/Lib/subprocess.py#L1214
        # To work around this, we pass in the fileno directly and hope that
        # it is valid.
        stdout_fileno = 1
        subprocess.run(
            command,
            stdout=stdout_fileno if verbose else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=build_directory,
            check=True,
            env=env)
    except subprocess.CalledProcessError as e:
        # Python 2 and 3 compatible way of getting the error object.
        _, error, _ = sys.exc_info()
        # error.output contains the stdout and stderr of the build attempt.
        message = error_prefix
        # `error` is a CalledProcessError (which has an `output`) attribute, but
        # mypy thinks it's Optional[BaseException] and doesn't narrow
        # type: ignore[union-attr]
        if hasattr(error, 'output') and error.output:
            # type: ignore[union-attr]
            message += f": {error.output.decode()}"
        raise RuntimeError(message) from e


class _CustomOpRunner:
    """_CustomOpRunner"""

    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        _pynative_executor.sync()
        inputs = []
        for arg in args:
            if isinstance(arg, StubTensor):
                inputs.append(_MsTensor(arg.stub_sync()))
            elif isinstance(arg, BaseTensor):
                inputs.append(_MsTensor(arg))
            else:
                inputs.append(arg)
        ret = self.func(*inputs)
        return self._convert_output(ret)

    def _convert_output(self, out):
        if isinstance(out, _MsTensor):
            return out.impl()
        if isinstance(out, tuple):
            return tuple(self._convert_output(t) for t in out)
        if isinstance(out, list):
            return list(self._convert_output(t) for t in out)
        return out


class CustomOpMuduleWrapper:
    """_CustomOpMuduleWrapper"""

    def __init__(self, module):
        self.module = module

    def __getattr__(self, name):
        if name not in self.__dict__:
            self.__dict__[name] = _CustomOpRunner(getattr(self.module, name))
        return self.__dict__[name]
