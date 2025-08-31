# coding=utf-8

import os
import sys
import subprocess
import functools
import pytest
import inspect
import tempfile
import numpy as np

from mindspore import Tensor


def match_array(actual, expected, error=0, err_msg=''):
    if isinstance(actual, (int, tuple, list, bool)):
        actual = np.asarray(actual)
    if isinstance(actual, Tensor):
        actual = actual.asnumpy()
    if isinstance(expected, (int, tuple, list, bool)):
        expected = np.asarray(expected)
    if isinstance(expected, Tensor):
        expected = expected.asnumpy()
    if error > 0:
        np.testing.assert_almost_equal(actual, expected, decimal=error, err_msg=err_msg)
    else:
        np.testing.assert_equal(actual, expected, err_msg=err_msg)


def run_in_subprocess_with_logging(env: dict = None, pytest_args: list = None):
    """
    一个增强版装饰器，在独立的子进程中运行测试，并捕获其详细日志。
    非常适合调试随机失败或需要特殊环境的用例。

    :param env: 需要为子进程设置的环境变量字典。
    :param pytest_args: 传递给子进程 pytest 命令的额外参数列表 (例如: ['-v', '-s'])。
    """
    if pytest_args is None:
        pytest_args = []

    def decorator(func):
        func_sig = inspect.signature(func)
        if 'request' not in func_sig.parameters:
            raise TypeError(
                f"The function '{func.__name__}' decorated with 'run_in_subprocess_with_logging' "
                "must include the 'request' fixture in its arguments."
            )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if os.environ.get("PYTEST_IN_SUBPROCESS") == "1":
                return func(*args, **kwargs)
            else:
                bound_args = func_sig.bind(*args, **kwargs)
                bound_args.apply_defaults()
                request = bound_args.arguments['request']

                test_node_id = request.node.nodeid

                sub_env = os.environ.copy()
                sub_env["PYTEST_IN_SUBPROCESS"] = "1"
                if env:
                    sub_env.update({str(k): str(v) for k, v in env.items()})

                # 1. 创建一个临时的日志文件来捕获所有输出
                with tempfile.NamedTemporaryFile(mode='w+', encoding='utf-8', delete=False, suffix=".log") as log_file:
                    log_filename = log_file.name
                    print(f"\n[Decorator] Log file for subprocess: {log_filename}")

                    # 2. 构造包含额外参数的 pytest 命令
                    command = [sys.executable, "-m", "pytest", test_node_id] + pytest_args
                    print(f"[Decorator] Running command: {' '.join(command)}")

                    # 3. 执行子进程，并将 stdout 和 stderr 都重定向到日志文件
                    result = subprocess.run(
                        command, env=sub_env, stdout=log_file, stderr=subprocess.STDOUT  # 将 stderr 合并到 stdout
                    )

                # 4. 检查结果，如果失败则读取并报告日志内容
                if result.returncode != 0:
                    with open(log_filename, 'r', encoding='utf-8') as f:
                        log_contents = f.read()

                    # 删除临时文件
                    os.remove(log_filename)

                    pytest.fail(
                        f"Subprocess test run for '{test_node_id}' failed with exit code {result.returncode}.\n"
                        f"--- Captured Log from {log_filename} ---\n{log_contents}",
                        pytrace=False,
                    )
                else:
                    # 成功后也可以选择删除日志文件
                    print(f"[Decorator] Subprocess for '{test_node_id}' finished successfully.")
                    os.remove(log_filename)

        return wrapper

    return decorator
