import os
import json
import tempfile
import argparse
from unittest.mock import patch
import mindspore.custom_compiler.setup as setup
from mindspore.custom_compiler.setup import CustomOOC, get_config


def test_parse_args():
    test_args = ['filename', '-o', 'host_path', '-k', 'kernel_path', '-i']
    with patch('sys.argv', test_args):
        res = get_config()
        assert res.op_host_path == "host_path"
        assert res.op_kernel_path == "kernel_path"
        assert res.install == True


def test_check_args():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir, op_kernel_path=temp_dir, soc_version="ascend310p",
                                        ascend_cann_package_path=temp_dir, install_path=temp_dir)
        custom_ooc = CustomOOC(input_args)
        custom_ooc._check_args()


def test_check_args_op_host():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir + "/test", op_kernel_path=temp_dir,
                                        soc_version="ascend310p",
                                        ascend_cann_package_path=temp_dir, install_path=temp_dir)
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._check_args()
        except ValueError as e:
            assert f"op host path [{temp_dir}/test] is not exist" in str(e)


def test_check_args_op_kernel():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir, op_kernel_path=temp_dir + "/test",
                                        soc_version="ascend310p",
                                        ascend_cann_package_path=temp_dir, install_path=temp_dir)
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._check_args()
        except ValueError as e:
            assert f"op kernel path [{temp_dir}/test] is not exist" in str(e)


def test_check_args_soc_version():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir, op_kernel_path=temp_dir, soc_version="ascend210p",
                                        ascend_cann_package_path=temp_dir, install_path=temp_dir)
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._check_args()
        except ValueError as e:
            assert "Unsupported soc version" in str(e)


def test_check_args_cann_path():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir, op_kernel_path=temp_dir, soc_version="ascend310p",
                                        ascend_cann_package_path=temp_dir + "/test", install_path=temp_dir)
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._check_args()
        except ValueError as e:
            assert f"ascend cann package path [{temp_dir}/test] is not valid path" in str(e)


def test_check_args_install_path():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir, op_kernel_path=temp_dir, soc_version="ascend310p",
                                        install_path=temp_dir + "/test")
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._check_args()
        except ValueError as e:
            assert f"Install path [{temp_dir}/test] is not valid path" in str(e)


def test_check_args_install():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(op_host_path=temp_dir, op_kernel_path=temp_dir,
                                        install=True)
        os.putenv('ASCEND_OPP_PATH', '')
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._check_args()
        except ValueError as e:
            assert "Can not find install path" in str(e)


def test_compile_config():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(ascend_cann_package_path=temp_dir, soc_version="ascend310p",
                                        vendor_name="test_case")
        custom_ooc = CustomOOC(input_args)
        custom_ooc._compile_config()
        dir_path, _ = os.path.split(setup.__file__)
        with open(os.path.join(dir_path, 'CMakePresets.json'), 'r', encoding='utf-8') as f:
            data = json.load(f)
        assert data['configurePresets'][0]["cacheVariables"]["ASCEND_CANN_PACKAGE_PATH"][
                   "value"] == temp_dir
        assert data['configurePresets'][0]["cacheVariables"]["ASCEND_COMPUTE_UNIT"][
                   "value"] == "ascend310p"
        assert data['configurePresets'][0]["cacheVariables"]["vendor_name"][
                   "value"] == "test_case"


def test_compile_config_cann_path_1():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(ascend_cann_package_path=temp_dir + "/test", soc_version="ascend310p",
                                        vendor_name="test_case")
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._compile_config()
        except RuntimeError as e:
            assert f"The path '{temp_dir}' is not a valid path" in str(e)


def test_compile_config_cann_path_2():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = argparse.Namespace(soc_version="ascend310p",
                                        vendor_name="test_case")
        os.environ.pop("ASCEND_AICPU_PATH", None)
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._compile_config()
        except RuntimeError as e:
            assert "Can not find cann package path" in str(e)


def test_clear():
    input_args = argparse.Namespace(clear=True)
    script_path, _ = os.path.split(__file__)
    with open(os.path.join(script_path, 'build.log'), 'w') as file:
        file.write('Hello, world!')
    with open(os.path.join(script_path, 'install.log'), 'w') as file:
        file.write('Hello, world!')
    os.mkdir(os.path.join(script_path, "build_out"))
    custom_ooc = CustomOOC(input_args)
    custom_ooc._clear()
    assert not os.path.exists(os.path.join(script_path, 'build.log'))
    assert not os.path.exists(os.path.join(script_path, 'install.log'))
    assert not os.path.exists(os.path.join(script_path, 'build_out'))


def test_install_custom():
    input_args = argparse.Namespace(clear=True)
    try:
        custom_ooc = CustomOOC(input_args)
        custom_ooc._install_custom()
    except RuntimeError as e:
        assert "Install failed" in str(e)


def test_compile_custom():
    with tempfile.TemporaryDirectory() as temp_dir:
        host_path = os.path.join(temp_dir, "op_host")
        kernel_path = os.path.join(temp_dir, "op_kernel")
        os.mkdir(host_path)
        os.mkdir(kernel_path)
        with open(os.path.join(host_path, 'host.cpp'), 'w') as file:
            file.write('Hello, world!')
        with open(os.path.join(kernel_path, 'kernel.cpp'), 'w') as file:
            file.write('Hello, world!')
        input_args = argparse.Namespace(op_host_path=host_path, op_kernel_path=kernel_path, soc_version="ascend310p",
                                        ascend_cann_package_path=temp_dir, install_path=temp_dir)
        try:
            custom_ooc = CustomOOC(input_args)
            custom_ooc._install_custom()
        except RuntimeError as e:
            assert "Compile failed" in str(e)
