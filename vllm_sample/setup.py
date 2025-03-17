from setuptools import setup
import setuptools
from setuptools.command.build_ext import build_ext
import os
import copy
import mindspore


class BuildExtension(build_ext):

    @classmethod
    def with_options(cls, **options):
        """Return a subclass with alternative constructor that extends any original keyword arguments to the original constructor with the given options."""
        class cls_with_options(cls):  # type: ignore[misc, valid-type]
            def __init__(self, *args, **kwargs):
                kwargs.update(options)
                super().__init__(*args, **kwargs)

        return cls_with_options

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.no_python_abi_suffix = kwargs.get("no_python_abi_suffix", False)

    def build_extensions(self) -> None:

        for extension in self.extensions:
            # Ensure at least an empty list of flags for 'cxx' and 'nvcc' when
            # extra_compile_args is a dict. Otherwise, default torch flags do
            # not get passed. Necessary when only one of 'cxx' and 'nvcc' is
            # passed to extra_compile_args in CUDAExtension, i.e.
            #   CUDAExtension(..., extra_compile_args={'cxx': [...]})
            # or
            #   CUDAExtension(..., extra_compile_args={'nvcc': [...]})
            if isinstance(extension.extra_compile_args, dict):
                for ext in ['cxx', 'nvcc']:
                    if ext not in extension.extra_compile_args:
                        extension.extra_compile_args[ext] = []

        # Save the original _compile method for later.
        original_compile = self.compiler._compile

        def append_std17_if_no_std_present(cflags) -> None:
            # NVCC does not allow multiple -std to be passed, so we avoid
            # overriding the option if the user explicitly passed it.
            cpp_format_prefix = '/{}:' if self.compiler.compiler_type == 'msvc' else '-{}='
            cpp_flag_prefix = cpp_format_prefix.format('std')
            cpp_flag = cpp_flag_prefix + 'c++17'
            if not any(flag.startswith(cpp_flag_prefix) for flag in cflags):
                cflags.append(cpp_flag)

        def unix_wrap_single_compile(obj, src, ext, cc_args, extra_postargs, pp_opts) -> None:
            # Copy before we make any modifications.
            cflags = copy.deepcopy(extra_postargs)

            append_std17_if_no_std_present(cflags)
            cflags.append("-D_GLIBCXX_USE_CXX11_ABI=0")

            original_compile(obj, src, ext, cc_args, cflags, pp_opts)

        self.compiler._compile = unix_wrap_single_compile

        build_ext.build_extensions(self)

    def _add_compile_flag(self, extension, flag):
        extension.extra_compile_args = copy.deepcopy(
            extension.extra_compile_args)
        if isinstance(extension.extra_compile_args, dict):
            for args in extension.extra_compile_args.values():
                args.append(flag)
        else:
            extension.extra_compile_args.append(flag)


def _get_ms_path():
    ms_path = mindspore.__file__
    ms_dir_path, _ = os.path.split(ms_path)
    return ms_dir_path


def _get_ascend_home():
    if "ASCEND_HOME_PATH" in os.environ:
        return os.environ["ASCEND_HOME_PATH"]

    else:
        return '/usr/local/Ascend/latest'


def include_paths():
    include_list = []

    _HERE = os.path.abspath(__file__)
    _MS_PATH, _ = os.path.split(_HERE)
    # _MS_PATH = os.path.dirname(os.path.dirname(_HERE))
    print(_MS_PATH)
    include_list.append(os.path.join(_MS_PATH, "include"))
    include_list.append(os.path.join(_MS_PATH, "include/core/include"))
    include_list.append(os.path.join(_MS_PATH, "include/third_party/"))
    include_list.append(os.path.join(
        _MS_PATH, "include/third_party/securec/include"))
    ascend_home_path = _get_ascend_home()
    include_list.append(os.path.join(ascend_home_path, "include"))
    include_list.append(os.path.join(
        ascend_home_path, "compiler/tikcpp/tikcfw"))
    return include_list
    # return ["/data3/yezichun/mindspore/build/mindspore/.mslib/pybind11_2.6.1_2b2fa9abc39031448a61f43ce4dfff70cec8227be6882a8a8958fa4bfd2cf7ac/include/",
    #         "/data3/yezichun/mindspore/mindspore/core/include/",
    #         "/data3/yezichun/mindspore/mindspore/ccsrc/",
    #         "/data3/yezichun/mindspore/ccsrc/backend/common/graph_kernel/test_api.h",
    #         "/data3/yezichun/mindspore/third_party/securec/include/",
    #         "/data3/yezichun/mindspore/third_party/",
    #         "/data3/yezichun/mindspore/build/mindspore/.mslib/nlohmann_json3101_3.10.1_4c2d4dd99c057cb33c42a1bdc637dcb52d4cf7a2bb49f333984316e6ae7dcf81/include/",
    #         "/data3/yezichun/mindspore/",
    #         "/home/jenkins0/workspace/ascend_package_install_dir/Milan_C19_20240814/latest/include",
    #         "/home/jenkins0/workspace/ascend_package_install_dir/Milan_C19_20240814/latest/compiler/tikcpp/tikcfw",
    #         ]


def library_paths():
    ms_dir_path = _get_ms_path()

    library_paths = []
    library_paths.append(os.path.join(ms_dir_path, "lib/"))
    ascend_home_path = _get_ascend_home()
    library_paths.append(os.path.join(ascend_home_path, "lib64/"))

    return library_paths
    # return ["/data3/yezichun/mindspore/build/package/mindspore/lib/",
    #         "/data3/yezichun/mindspore/build/mindspore/mindspore/ccsrc/plugin/device/ascend/",
    #         "/data3/yezichun/mindspore/mytest/custom_op/vllm_sample/out/lib64",
    #         "/home/jenkins0/workspace/ascend_package_install_dir/Milan_C19_20240814/latest/lib64",
    #         "/home/jenkins0/workspace/ascend_package_install_dir/Milan_C19_20240814/latest/tools/simulator/Ascend910B4/lib",
    #         ]


def MSCppExtension(name, sources, *args, **kwargs):
    """
    Create a :class:`setuptools.Extension` for C++.

    Convenience method that creates a :class:`setuptools.Extension` with the
    bare minimum (but often sufficient) arguments to build a C++ extension.

    All arguments are forwarded to the :class:`setuptools.Extension`
    constructor. Full list arguments can be found at
    https://setuptools.pypa.io/en/latest/userguide/ext_modules.html#extension-api-reference

    Example:
        >>> # xdoctest: +SKIP
        >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_CPP_EXT)
        >>> from setuptools import setup
        >>> from torch.utils.cpp_extension import BuildExtension, MSCppExtension
        >>> setup(
        ...     name='extension',
        ...     ext_modules=[
        ...         MSCppExtension(
        ...             name='extension',
        ...             sources=['extension.cpp'],
        ...             extra_compile_args=['-g'],
        ...             extra_link_args=['-Wl,--no-as-needed', '-lm'])
        ...     ],
        ...     cmdclass={
        ...         'build_ext': BuildExtension
        ...     })
    """
    include_dirs = kwargs.get('include_dirs', [])
    include_dirs += include_paths()
    kwargs['include_dirs'] = include_dirs

    library_dirs = kwargs.get('library_dirs', [])
    library_dirs += library_paths()
    kwargs['library_dirs'] = library_dirs

    libraries = kwargs.get('libraries', [])
    libraries.append('mindspore_core')
    libraries.append('mindspore_backend')
    libraries.append('ascendcl')

    kwargs['libraries'] = libraries

    kwargs['language'] = 'c++'
    return setuptools.Extension(name, sources, *args, **kwargs)


setup(
    name='npu_ops',
    ext_modules=[
        MSCppExtension(
            'npu_ops', ['npu_ops.cpp'],
            library_dirs=[
                "/data3/yezichun/mindspore/mytest/custom_op/vllm_sample/out/lib64"],
            libraries=["ascendc_kernels_npu"]
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
