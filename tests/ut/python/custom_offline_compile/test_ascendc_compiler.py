import os
import tempfile
import argparse
from unittest.mock import patch
from mindspore.custom_compiler.setup import *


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
        check_args(input_args)


def test_check_args_op_host():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict(
            [('op_host_path', temp_dir + "/test"), ('op_kernel_path', temp_dir), ('soc_version', 'ascend310p'),
             ('ascend_cann_package_path', temp_dir)])
        try:
            check_args(input_args)
        except ValueError as e:
            assert f"op host path [{temp_dir}/test] is not exist" in str(e)


def test_check_args_op_kernel():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict(
            [('op_host_path', temp_dir), ('op_kernel_path', temp_dir + "/test"), ('soc_version', 'ascend310p'),
             ('ascend_cann_package_path', temp_dir)])
        try:
            check_args(input_args)
        except ValueError as e:
            assert f"op kernel path [{temp_dir}/test] is not exist" in str(e)


def test_check_args_soc_version():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict(
            [('op_host_path', temp_dir), ('op_kernel_path', temp_dir), ('soc_version', 'ascend210'),
             ('ascend_cann_package_path', temp_dir)])
        try:
            check_args(input_args)
        except ValueError as e:
            assert "Unsupported soc version" in str(e)


def test_check_args_cann_path():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict(
            [('op_host_path', temp_dir), ('op_kernel_path', temp_dir),
             ('ascend_cann_package_path', temp_dir + '/test')])
        try:
            check_args(input_args)
        except ValueError as e:
            assert f"ascend cann package path [{temp_dir}/test] is not valid path" in str(e)


def test_check_args_install_path():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict(
            [('op_host_path', temp_dir), ('op_kernel_path', temp_dir), ('install_path', temp_dir + '/test')])
        try:
            check_args(input_args)
        except ValueError as e:
            assert f"Install path [{temp_dir}/test] is not valid path" in str(e)


def test_check_args_install():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict(
            [('op_host_path', temp_dir), ('op_kernel_path', temp_dir), ('install', True)])
        os.putenv('ASCEND_OPP_PATH', '')
        try:
            check_args(input_args)
        except ValueError as e:
            assert "Can not find install path" in str(e)


def test_clear():
    input_args = dict([('clear', True)])
    script_path, _ = os.path.split(__file__)
    with open(os.path.join(script_path, 'build.log'), 'w') as file:
        file.write('Hello, world!')
    with open(os.path.join(script_path, 'install.log'), 'w') as file:
        file.write('Hello, world!')
    os.mkdir(os.path.join(script_path, "build_out"))
    clear(input_args)
    assert not os.path.exists(os.path.join(script_path, 'build.log'))
    assert not os.path.exists(os.path.join(script_path, 'install.log'))
    assert not os.path.exists(os.path.join(script_path, 'build_out'))


def test_install_custom():
    with tempfile.TemporaryDirectory() as temp_dir:
        input_args = dict([('install', True)])
        try:
            install_custom(input_args)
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
        input_args = dict(
            [('op_host_path', host_path), ('op_kernel_path', kernel_path), ('soc_version', 'ascend310p'),
             ('ascend_cann_package_path', temp_dir), ('install_path', temp_dir)])
        try:
            install_custom(input_args)
        except RuntimeError as e:
            assert "Compile failed" in str(e)
