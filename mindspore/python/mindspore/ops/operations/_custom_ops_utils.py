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

import importlib
import os
import shlex
import subprocess
import sysconfig
import time
import re
from mindspore import log as logger


class VersionManager:
    """version manager"""

    def __init__(self):
        self.entries = {}  # module_name : (version, hash)

    def _get_version(self, module_name):
        """get version"""
        return self.entries.get(module_name, (None, None))[0]

    def _update_version_if_changed(self, module_name, sources, build_args, build_dir):
        """update version if changed"""
        hash_value = self._update_hash(0, build_dir)
        hash_value = self._update_sources_hash(hash_value, sources)
        hash_value = self._update_args_hash(hash_value, build_args)

        entry = self.entries.get(module_name)
        if entry is None:
            self.entries[module_name] = entry = (0, hash_value)
        elif hash_value != entry[1]:
            self.entries[module_name] = entry = (entry[0] + 1, hash_value)

        return entry[0]

    def _update_hash(self, seed, value):
        """update hash value"""
        # Good old boost::hash_combine
        return seed ^ (hash(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2))

    def _update_sources_hash(self, hash_value, sources):
        """hash source files"""
        for filename in sources:
            with open(filename) as file:
                hash_value = self._update_hash(hash_value, file.read())
        return hash_value

    def _update_args_hash(self, hash_value, build_args):
        """hash build arguments"""
        for group in build_args:
            if group:
                for argument in group:
                    hash_value = self._update_hash(hash_value, argument)
        return hash_value

    def check_version(self, name, sources, cflags, ldflags, include_paths, build_dir):
        """check version"""
        old_version = self._get_version(name)
        version = self._update_version_if_changed(name, sources, [cflags, ldflags, include_paths], build_dir)
        logger.info(f'Build module {name}, version={version}')
        if version > 0:
            if version != old_version:
                logger.info(
                    f'The conditions for extension module {name} have changed. '
                    f'Updating to version {version} and re-building as {name}_v{version}.'
                )
            name = f'{name}_v{version}'

        if version != old_version:
            return True
        logger.info(f'No modifications detected for extension module {name}')
        return False


version_manager = VersionManager()


class FileLocker:
    """FileLocker"""

    def __init__(self, build_dir):
        """FileLocker"""
        self.lock_file_name = os.path.join(build_dir, 'build.lock')
        self.lock_fd = None

    def try_lock(self):
        """Acquire a file-based lock."""
        try:
            self.lock_fd = os.open(self.lock_file_name, os.O_CREAT | os.O_EXCL)
            return True
        except FileExistsError:
            return False

    def release_lock(self):
        """Release the file-based lock."""
        if self.lock_fd is not None:
            os.close(self.lock_fd)
            self.lock_fd = None
        os.remove(self.lock_file_name)

    def wait(self):
        """Wait until lock is released."""
        while os.path.exists(self.lock_file_name):
            time.sleep(0.5)


class ExtensionLoader:
    """ExtensionLoader"""

    def __init__(self):
        """ExtensionLoader"""

    def _get_build_directory(self, module_name):
        """Get build directory."""
        build_root = os.environ.get('MS_COMPILER_CACHE_PATH')
        if build_root is None:
            build_root = os.path.realpath("./kernel_meta")
        logger.info(f'Using {build_root} as MindSpore extensions root...')

        build_dir = os.path.join(build_root, module_name)
        if not os.path.exists(build_dir):
            os.makedirs(build_dir, exist_ok=True)
        return build_dir

    def _compile(self, name, sources, cflags, ldflags, include_paths, build_dir):
        """Compile."""
        if version_manager.check_version(name, sources, cflags, ldflags, include_paths, build_dir):
            locker = FileLocker(build_dir)
            if locker.try_lock():
                try:
                    self._write_ninja_file_and_build_library(name, sources, cflags, ldflags, include_paths, build_dir)
                finally:
                    locker.release_lock()
            else:
                locker.wait()
        logger.info(f'Loading extension module {name}...')
        return self._import_module(name, build_dir)

    def _import_module(self, module_name, path):
        """Import module from library."""
        filepath = os.path.join(path, f"{module_name}.so")
        spec = importlib.util.spec_from_file_location(module_name, filepath)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _verify_ninja_availability(self):
        """Check ninja is available."""
        try:
            subprocess.check_output('ninja --version'.split())
        except Exception:
            raise RuntimeError("Ninja is required to load C++ extensions")

    def _write_ninja_file_and_build_library(self, module_name, sources, cflags, ldflags, include_paths, build_dir):
        """Write ninja file and build library."""
        self._verify_ninja_availability()

        ninja_build_file = os.path.join(build_dir, 'build.ninja')
        logger.info(f'Save ninja build file {ninja_build_file}.')
        self._write_ninja_file(ninja_build_file, module_name, sources, cflags, ldflags, include_paths)

        logger.info(f'Building extension module {module_name}.')
        self._run_ninja_build(build_dir, module_name)

    def _write_ninja_file(self, fname, name, sources, extra_cflags, extra_ldflags, extra_include_paths):
        """Write ninja file."""
        python_include_path = sysconfig.get_path('include', scheme='posix_prefix')
        python_includes = [python_include_path] if python_include_path is not None else []
        cflags = [f'-DMS_EXTENSION_NAME={name}', "-D_GLIBCXX_USE_CXX11_ABI=0"]
        cflags += [f'-I{shlex.quote(os.path.abspath(include.strip()))}' for include in extra_include_paths]
        cflags += [f'-isystem {shlex.quote(include)}' for include in python_includes]
        cflags += ['-fPIC', '-std=c++17']
        cflags += extra_cflags
        cflags = [flag.strip() for flag in cflags]

        # '/path/to/file.cpp' -> 'file'
        objs = [os.path.splitext(os.path.basename(src))[0] + ".o" for src in sources]
        sources = [os.path.abspath(file) for file in sources]
        ldflags = ['-shared'] + [flag.strip() for flag in extra_ldflags]
        target = name + '.so'

        config = ['ninja_required_version = 1.3']
        config.append('cxx = ' + os.environ.get('CXX', 'g++'))

        flags = [f'cflags = {" ".join(cflags)}']
        flags.append(f'ldflags = {" ".join(ldflags)}')

        compile_rule = ['rule compile']
        compile_rule.append('  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out')
        compile_rule.append('  depfile = $out.d')
        compile_rule.append('  deps = gcc')

        build = [f'build {obj.replace(" ", "$ ")}: compile {src.replace(" ", "$ ")}' for src, obj in zip(sources, objs)]

        link_rule = ['rule link', '  command = $cxx $in $ldflags -o $out']
        link = [f'build {target}: link {" ".join(objs)}']
        default = [f'default {target}']

        blocks = [config, flags, compile_rule, link_rule, build, link, default]
        content = "\n\n".join("\n".join(b) for b in blocks) + "\n"

        if os.path.exists(fname):
            with open(fname) as f:
                old_content = f.read()
            if old_content == content:
                return

        with open(fname, 'w') as source_file:
            source_file.write(content)

    def _run_ninja_build(self, build_dir, module_name):
        """Run ninja build."""
        cmd = ['ninja', '-v']
        env = os.environ.copy()

        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=build_dir, check=True, env=env)
            # If the build succeeds, do nothing with the output (silent)
        except subprocess.CalledProcessError as e:
            # Capture the error details
            stderr_output = e.stderr.decode() if e.stderr else ""
            stdout_output = e.stdout.decode() if e.stdout else ""
            full_output = stderr_output + stdout_output

            # Format the error message
            msg = f"Error building extension '{module_name}': {full_output}"

            # In multi-card situation, only one process build the library.
            # When building failed, the old extension library should be removed.
            so_file = os.path.join(build_dir, f"{module_name}.so")
            if os.path.exists(so_file):
                os.remove(so_file)
            raise RuntimeError(msg) from e

    def load(self, module_name, sources, extra_cflags=None, extra_ldflags=None, extra_include_paths=None):
        """Build and load module."""
        src = [sources] if isinstance(sources, str) else sources
        build_dir = self._get_build_directory(module_name)
        return self._compile(module_name, src, extra_cflags, extra_ldflags, extra_include_paths, build_dir)


class CustomCodeGenerator:
    """A class to generate custom C++ code based on input and output types."""

    def __init__(self):
        """Initialize the CustomCodeGenerator with the header content."""
        self.header = """
#include <vector>
#include "acl/acl_base.h"
                        
typedef struct aclOpExecutor aclOpExecutor;
typedef struct aclTensor aclTensor;
typedef struct aclScalar aclScalar;
typedef struct aclIntArray aclIntArray;
typedef struct aclFloatArray aclFloatArray;
typedef struct aclBoolArray aclBoolArray;
typedef struct aclTensorList aclTensorList;
typedef struct aclScalarList aclScalarList;
                                """.strip()

    def generate_code(self, func_name, inputs_types, outputs_types, file_path):
        """Generate C++ code based on the provided function name, input types, and output types.

        Args:
            func_name (str): The name of the function to generate.
            inputs_type (str): A comma-separated string of input types.
            outputs_type (str): A comma-separated string of output types.

        Returns:
            str: The generated C++ code.
        """

        # inputs_types = re.split(r'[,\s]+', inputs_type.strip())
        # outputs_types = re.split(r'[,\s]+', outputs_type.strip())

        inputs_code = []
        for i, typ in enumerate(inputs_types):
            if typ == "tensor":
                inputs_code.append(f"  aclTensor *input{i} = static_cast<aclTensor *>(inputs[{i}]);")
            elif typ == "int":
                inputs_code.append(f"  int64_t *input{i} = static_cast<int64_t *>(inputs[{i}]);")
            elif typ == "float":
                inputs_code.append(f"  float *input{i} = static_cast<float *>(inputs[{i}]);")
            elif typ == "bool":
                inputs_code.append(f"  bool *input{i} = static_cast<bool *>(inputs[{i}]);")
            elif typ == "string":
                inputs_code.append(f"  const char **input{i} = static_cast<const char **>(inputs[{i}]);")
            else:
                raise RuntimeError("Unsupported input type: {}".format(typ))

        outputs_code = []
        for i, typ in enumerate(outputs_types):
            if typ == "tensor":
                outputs_code.append(f"  aclTensor *output{i} = static_cast<aclTensor *>(outputs[{i}]);")
            else:
                raise RuntimeError("Unsupported output type: {}".format(typ))

        func_params = []
        for i in range(len(inputs_types)):
            if inputs_types[i] == "tensor":
                func_params.append(f"input{i}")
            elif inputs_types[i] in ["int", "float", "bool", "string"]:
                func_params.append(f"*input{i}")
            else:
                raise RuntimeError("Unsupported input type: {}".format(inputs_types[i]))

        for i in range(len(outputs_types)):
            if outputs_types[i] in ["tensor"]:
                func_params.append(f"output{i}")
            else:
                raise RuntimeError("Unsupported output type: {}".format(outputs_types[i]))

        func_params.append("workspace_size")
        func_params.append("executor")

        input_declarations = ', '.join([self.get_type_declaration(t) for t in inputs_types])
        output_declarations = ', '.join([self.get_type_declaration(t) for t in outputs_types])

        code = """
{header}
        
extern "C" int {func_name}GetWorkSpaceSize(void *func_ptr, std::vector<void *> inputs, std::vector<void *> outputs,
                           uint64_t *workspace_size, aclOpExecutor **executor) {{
  using FuncType = int (*)({input_declarations}, {output_declarations}, uint64_t *, aclOpExecutor **);
  auto func = reinterpret_cast<FuncType>(func_ptr);
{inputs_code}
{outputs_code}
  return func({func_params});
}}""".format(
            header=self.header,
            func_name=func_name,
            input_declarations=input_declarations,
            output_declarations=output_declarations,
            inputs_code=";\n".join(inputs_code),
            outputs_code=";\n".join(outputs_code),
            func_params=", ".join(func_params)
        )

        file_path = os.path.abspath(file_path)
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, 'w') as f:
            f.write(code)

    def get_type_declaration(self, typ):
        """Get the C++ type declaration based on the type.

       Args:
           typ (str): The type for which to get the declaration.

       Returns:
           str: The C++ type declaration.
       """
        if typ == "tensor":
            return "aclTensor *"
        elif typ == "int":
            return "int64_t"
        elif typ == "float":
            return "float"
        elif typ == "bool":
            return "bool"
        elif typ == "string":
            return "const char *"
        else:
            return "void *"
