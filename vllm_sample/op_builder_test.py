from typing import List, Optional, Union
import importlib
import importlib.abc
import os
import shlex
import subprocess
import sys
import sysconfig
import collections
import os
from abc import ABC, abstractmethod
import mindspore
import numpy as np
import mindspore
from mindspore.ops.auto_generate import MatMul
from mindspore.common.api import _pynative_executor

ASCEND_HOME_PATH = "ASCEND_HOME_PATH"


def get_default_build_root() -> str:
    return os.path.realpath("./kernel_meta")


def _get_build_directory(name: str, verbose: bool) -> str:
    root_extensions_directory = os.environ.get('MS_COMPILER_CACHE_PATH')
    if root_extensions_directory is None:
        root_extensions_directory = get_default_build_root()

    if verbose:
        print(
            f'Using {root_extensions_directory} as MindSpore extensions root...', file=sys.stderr)

    build_directory = os.path.join(root_extensions_directory, name)
    if not os.path.exists(build_directory):
        if verbose:
            print(
                f'Creating extension directory {build_directory}...', file=sys.stderr)
        # This is like mkdir -p, i.e. will also create parent directories.
        os.makedirs(build_directory, exist_ok=True)

    return build_directory


def load(name,
         sources: Union[str, List[str]],
         extra_cflags=None,
         extra_cuda_cflags=None,
         extra_ldflags=None,
         extra_include_paths=None,
         build_directory=None,
         verbose=False):

    return _jit_compile(
        name,
        [sources] if isinstance(sources, str) else sources,
        extra_cflags,
        extra_cuda_cflags,
        extra_ldflags,
        extra_include_paths,
        build_directory or _get_build_directory(name, verbose),
        verbose)


def update_hash(seed, value):
    # Good old boost::hash_combine
    # https://www.boost.org/doc/libs/1_35_0/doc/html/boost/hash_combine_id241013.html
    return seed ^ (hash(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2))


def hash_source_files(hash_value, source_files):
    for filename in source_files:
        with open(filename) as file:
            hash_value = update_hash(hash_value, file.read())
    return hash_value


def hash_build_arguments(hash_value, build_arguments):
    for group in build_arguments:
        if group:
            for argument in group:
                hash_value = update_hash(hash_value, argument)
    return hash_value


Entry = collections.namedtuple('Entry', 'version, hash')


class ExtensionVersioner:
    def __init__(self):
        self.entries = {}

    def get_version(self, name):
        entry = self.entries.get(name)
        return None if entry is None else entry.version

    def bump_version_if_changed(self,
                                name,
                                source_files,
                                build_arguments,
                                build_directory,
                                ):
        hash_value = 0
        hash_value = hash_source_files(hash_value, source_files)
        hash_value = hash_build_arguments(hash_value, build_arguments)
        hash_value = update_hash(hash_value, build_directory)

        entry = self.entries.get(name)
        if entry is None:
            self.entries[name] = entry = Entry(1, hash_value)
        elif hash_value != entry.hash:
            self.entries[name] = entry = Entry(entry.version + 1, hash_value)

        return entry.version


JIT_EXTENSION_VERSIONER = ExtensionVersioner()


def _jit_compile(name,
                 sources,
                 extra_cflags,
                 extra_cuda_cflags,
                 extra_ldflags,
                 extra_include_paths,
                 build_directory: str,
                 verbose: bool
                 ) -> None:

    old_version = JIT_EXTENSION_VERSIONER.get_version(name)
    version = JIT_EXTENSION_VERSIONER.bump_version_if_changed(
        name,
        sources,
        build_arguments=[extra_cflags, extra_cuda_cflags,
                         extra_ldflags, extra_include_paths],
        build_directory=build_directory
    )
    print("version is: ", version)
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
                extra_cuda_cflags=extra_cuda_cflags or [],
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
    filepath = os.path.join(path, f"{module_name}.so")
    # https://stackoverflow.com/questions/67631/how-to-import-a-module-given-the-full-path
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert isinstance(spec.loader, importlib.abc.Loader)
    spec.loader.exec_module(module)
    return module


def is_ninja_available():
    """Return ``True`` if the `ninja <https://ninja-build.org/>`_ build system is available on the system, ``False`` otherwise."""
    try:
        subprocess.check_output('ninja --version'.split())
    except Exception:
        return False
    else:
        return True


def verify_ninja_availability():
    """Raise ``RuntimeError`` if `ninja <https://ninja-build.org/>`_ build system is not available on the system, does nothing otherwise."""
    if not is_ninja_available():
        raise RuntimeError("Ninja is required to load C++ extensions")


def get_cxx_compiler():

    compiler = os.environ.get('CXX', 'g++')
    return compiler


def include_paths():
    return ["/data3/yezichun/./mindspore/build/mindspore/.mslib/pybind11_2.6.1_2b2fa9abc39031448a61f43ce4dfff70cec8227be6882a8a8958fa4bfd2cf7ac/include/",
            "/data3/yezichun/mindspore/mindspore/core/include/",
            "/data3/yezichun/mindspore/mindspore/ccsrc/",
            "/data3/yezichun/mindspore/ccsrc/backend/common/graph_kernel/test_api.h",
            "/data3/yezichun/mindspore/third_party/securec/include/",
            "/data3/yezichun/mindspore/third_party/",
            "/data3/yezichun/mindspore/build/mindspore/.mslib/nlohmann_json3101_3.10.1_4c2d4dd99c057cb33c42a1bdc637dcb52d4cf7a2bb49f333984316e6ae7dcf81/include/",
            "/data3/yezichun/mindspore/",
            "/home/jenkins0/workspace/ascend_package_install_dir/Milan_C19_20240814/latest/include",
            "/home/jenkins0/workspace/ascend_package_install_dir/Milan_C19_20240814/latest/compiler/tikcpp/tikcfw",
            ]


def _write_ninja_file_and_build_library(
        name,
        sources: List[str],
        extra_cflags,
        extra_cuda_cflags,
        extra_ldflags,
        extra_include_paths,
        build_directory: str,
        verbose: bool) -> None:
    verify_ninja_availability()

    build_file_path = os.path.join(build_directory, 'build.ninja')
    if verbose:
        print(
            f'Emitting ninja build file {build_file_path}...', file=sys.stderr)
    # NOTE: Emitting a new ninja build file does not cause re-compilation if
    # the sources did not change, so it's ok to re-emit (and it's fast).
    _write_ninja_file_to_build_library(
        path=build_file_path,
        name=name,
        sources=sources,
        extra_cflags=extra_cflags or [],
        extra_cuda_cflags=extra_cuda_cflags or [],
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
                                       extra_cuda_cflags,
                                       extra_ldflags,
                                       extra_include_paths,
                                       ) -> None:
    extra_cflags = [flag.strip() for flag in extra_cflags]
    extra_cuda_cflags = [flag.strip() for flag in extra_cuda_cflags]
    extra_ldflags = [flag.strip() for flag in extra_ldflags]
    extra_include_paths = [flag.strip() for flag in extra_include_paths]

    # Turn into absolute paths so we can emit them into the ninja build
    # file wherever it is.
    user_includes = [os.path.abspath(file) for file in extra_include_paths]

    # include_paths() gives us the location of torch/extension.h
    system_includes = include_paths()
    # sysconfig.get_path('include') gives us the location of Python.h
    # Explicitly specify 'posix_prefix' scheme on non-Windows platforms to workaround error on some MacOS
    # installations where default `get_path` points to non-existing `/Library/Python/M.m/include` folder
    python_include_path = sysconfig.get_path(
        'include', scheme='posix_prefix')
    if python_include_path is not None:
        system_includes.append(python_include_path)

    common_cflags = []
    common_cflags.append(f'-DMS_EXTENSION_NAME={name}')

    common_cflags += [
        f'-I{shlex.quote(include)}' for include in user_includes]
    common_cflags += [
        f'-isystem {shlex.quote(include)}' for include in system_includes]

    common_cflags += ["-D_GLIBCXX_USE_CXX11_ABI=0"]

    cflags = common_cflags + ['-fPIC', '-std=c++17'] + extra_cflags

    cuda_flags = None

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
        cuda_cflags=cuda_flags,
        cuda_post_cflags=None,
        cuda_dlink_post_cflags=None,
        sources=sources,
        objects=objects,
        ldflags=ldflags,
        library_target=library_target)


def _write_ninja_file(path,
                      cflags,
                      post_cflags,
                      cuda_cflags,
                      cuda_post_cflags,
                      cuda_dlink_post_cflags,
                      sources,
                      objects,
                      ldflags,
                      library_target
                      ) -> None:
    r"""Write a ninja file that does the desired compiling and linking.

    `path`: Where to write this file
    `cflags`: list of flags to pass to $cxx. Can be None.
    `post_cflags`: list of flags to append to the $cxx invocation. Can be None.
    `cuda_cflags`: list of flags to pass to $nvcc. Can be None.
    `cuda_postflags`: list of flags to append to the $nvcc invocation. Can be None.
    `sources`: list of paths to source files
    `objects`: list of desired paths to objects, one per source.
    `ldflags`: list of flags to pass to linker. Can be None.
    `library_target`: Name of the output library. Can be None; in that case,
                      we do no linking.
    `with_cuda`: If we should be compiling with CUDA.
    """
    def sanitize_flags(flags):
        if flags is None:
            return []
        else:
            return [flag.strip() for flag in flags]

    cflags = sanitize_flags(cflags)
    post_cflags = sanitize_flags(post_cflags)
    cuda_cflags = sanitize_flags(cuda_cflags)
    cuda_post_cflags = sanitize_flags(cuda_post_cflags)
    cuda_dlink_post_cflags = sanitize_flags(cuda_dlink_post_cflags)
    ldflags = sanitize_flags(ldflags)

    # Sanity checks...
    assert len(sources) == len(objects)
    assert len(sources) > 0

    compiler = get_cxx_compiler()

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

    compile_rule.append(
        '  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out $post_cflags')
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
        # 1) If the stdout encoding is not utf-8, setuptools detachs __stdout__.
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


class MindSpeedOpBuilder(ABC):
    _cann_path = None
    _mindspore_path = None
    _cann_version = None
    _loaded_ops = {}

    def __init__(self, name):
        self.name = name
        self._cann_path = self.get_cann_path()

        self._mindspore_path = os.path.dirname(
            os.path.abspath(mindspore.__file__))

    def get_cann_path(self):
        if ASCEND_HOME_PATH in os.environ and os.path.exists(os.environ[ASCEND_HOME_PATH]):
            return os.environ[ASCEND_HOME_PATH]
        return None

    @abstractmethod
    def sources(self):
        ...

    def include_paths(self):
        include_list = []
        _HERE, _ = os.path.split(os.path.abspath(__file__))
        include_list.append(os.path.join(_HERE, "include"))
        include_list.append(os.path.join(_HERE, "include/core/include"))
        include_list.append(os.path.join(_HERE, "include/third_party/"))
        include_list.append(os.path.join(
            _HERE, "include/third_party/securec/include"))
        include_list.append(os.path.join(self._cann_path, "include"))
        include_list.append(os.path.join(
            self._cann_path, "compiler/tikcpp/tikcfw"))

        return include_list

    def cxx_args(self):
        args = ['-fstack-protector-all', '-Wl,-z,relro,-z,now,-z,noexecstack', '-fPIC', '-pie',
                '-Wl,--disable-new-dtags,--rpath', '-s']
        return args

    def extra_ldflags(self):
        flags = [
            '-L' + os.path.join(self._cann_path, 'lib64'), '-lascendcl',
            '-L' + os.path.join(self._mindspore_path,
                                'lib'), '-lmindspore_core', '-lmindspore_backend'
        ]
        return flags

    def load(self, verbose=True):
        if self.name in __class__._loaded_ops:
            return __class__._loaded_ops[self.name]

        op_module = load(name=self.name,
                         sources=self.sources(),
                         extra_include_paths=self.include_paths(),
                         extra_cflags=self.cxx_args(),
                         extra_ldflags=self.extra_ldflags(),
                         verbose=verbose)
        __class__._loaded_ops[self.name] = op_module

        return op_module


class NpuOpBuilder(MindSpeedOpBuilder):
    OP_NAME = "npu_ops"

    def __init__(self):
        super(NpuOpBuilder, self).__init__(self.OP_NAME)

    def extra_ldflags(self):
        flags = super().extra_ldflags()
        flags.append(
            "-L/data3/yezichun/mindspore/mytest/custom_op/vllm_sample/out/lib64")
        flags.append("-lascendc_kernels_npu")
        return flags

    def sources(self):
        return ['npu_ops.cpp', ]


class DenseCell(mindspore.nn.Cell):
    def __init__(self):
        super(DenseCell, self).__init__()
        self.dense = MatMul()
        self.add_ascendc = NpuOpBuilder().load().add_ascendc_neo

    def construct(self, x, w):
        out = self.dense(x, w)
        res = mindspore.ops.ZerosLike()(out)

        _pynative_executor.sync()
        out = out.stub_sync()
        res = res.stub_sync()
        print(out)
        return self.add_ascendc(out, out, 16)


def random_input(shape, dtype=np.float16):
    return np.array(np.random.randn(*shape), dtype=dtype)


def dense_case(shape_w, shape_x):
    dense_cell = DenseCell()
    mindspore.context.set_context(
        mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
    x = random_input(shape_x)
    w = random_input(shape_w)
    x_ms = mindspore.tensor(x)
    w_ms = mindspore.tensor(w)

    actual = dense_cell(x_ms, w_ms)
    print(actual.asnumpy())


if __name__ == "__main__":
    dense_case((4, 4), (4, 4))
