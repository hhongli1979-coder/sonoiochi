# pylint: disable=protected-access
"""Test profiler logger."""
import os
import logging
import unittest
import multiprocessing
from unittest.mock import patch, MagicMock
import tempfile
import shutil


# 创建一个 mock 的 PathManager
mock_path_manager = MagicMock()
mock_path_manager.make_dir_safety = MagicMock()
mock_path_manager.check_directory_path_writeable = MagicMock()

# 在导入 ProfilerLogger 之前先 mock PathManager
with patch('mindspore.profiler.common.path_manager.PathManager', mock_path_manager):
    from mindspore.profiler.common.log import ProfilerLogger

def _ensure_log_dir(output_dir: str) -> str:
    """Helper function to ensure log directory exists."""
    log_dir = os.path.join(output_dir, ProfilerLogger.DEFAULT_LOG_DIR)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir

def _write_logs_in_process(output_dir: str, msg: str) -> None:
    """Helper function to write logs in a separate process."""
    try:
        _ensure_log_dir(output_dir)
        ProfilerLogger.init_logger(output_dir)
        logger = ProfilerLogger.get_logger()
        logger.info(msg)
        ProfilerLogger.close()
    except Exception as e:
        print(f"Process {os.getpid()} error: {str(e)}")
        raise

class TestProfilerLogger(unittest.TestCase):
    """Test cases for ProfilerLogger."""

    def setUp(self):
        """Create temporary test directory."""
        self.temp_dir = tempfile.mkdtemp(prefix='test_profiler_logger_')
        ProfilerLogger._instance = None
        # 重置 mock 的调用计数
        mock_path_manager.make_dir_safety.reset_mock()
        mock_path_manager.check_directory_path_writeable.reset_mock()
        # 确保日志目录存在
        self.log_dir = _ensure_log_dir(self.temp_dir)

    def tearDown(self):
        """Clean up temporary files and reset logger."""
        ProfilerLogger.close()
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_init_logger_should_success_when_path_valid(self):
        """Test init_logger with valid path."""
        ProfilerLogger.init_logger(self.temp_dir)

        # 验证 PathManager 调用
        mock_path_manager.make_dir_safety.assert_called_once_with(self.log_dir)
        mock_path_manager.check_directory_path_writeable.assert_called_once_with(self.log_dir)

        # 验证 logger 初始化
        logger = ProfilerLogger.get_logger()
        self.assertIsInstance(logger, logging.Logger)
        self.assertEqual(logger.name, ProfilerLogger.DEFAULT_LOGGER_NAME)
        self.assertEqual(logger.level, ProfilerLogger.DEFAULT_LOG_LEVEL)

    def test_logger_should_rotate_when_max_bytes_exceeded(self):
        """Test log rotation when file size exceeds limit."""
        ProfilerLogger.init_logger(self.temp_dir)
        logger = ProfilerLogger.get_logger()

        # 写入超过最大大小的日志
        large_msg = "x" * (ProfilerLogger.MAX_BYTES + 1000)
        logger.info(large_msg)

        # 验证文件被分割
        log_files = [f for f in os.listdir(self.log_dir) if f.startswith("profiler_")]
        self.assertGreaterEqual(len(log_files), 2)  # 至少有一个主文件和一个备份文件

    def test_logger_should_write_to_file_when_initialized(self):
        """Test actual log file writing."""
        test_message = "Test log message"

        ProfilerLogger.init_logger(self.temp_dir)
        logger = ProfilerLogger.get_logger()
        logger.info(test_message)
        ProfilerLogger.close()

        # 查找并验证日志文件
        log_files = [f for f in os.listdir(self.log_dir) if f.startswith("profiler_") and f.endswith(".log")]
        self.assertEqual(len(log_files), 1)

        # 验证日志内容
        log_file_path = os.path.join(self.log_dir, log_files[0])
        with open(log_file_path, 'r', encoding='utf-8') as f:
            log_content = f.read()
            self.assertIn(test_message, log_content)

    def test_init_logger_should_not_reinit_when_already_initialized(self):
        """Test init_logger when logger already exists."""
        # 确保日志目录存在
        log_dir = os.path.join(self.temp_dir, ProfilerLogger.DEFAULT_LOG_DIR)
        os.makedirs(log_dir, exist_ok=True)

        # 第一次初始化
        ProfilerLogger.init_logger(self.temp_dir)
        first_logger = ProfilerLogger.get_logger()

        # 重置 mock 的调用计数
        mock_path_manager.make_dir_safety.reset_mock()
        mock_path_manager.check_directory_path_writeable.reset_mock()

        # 第二次初始化
        ProfilerLogger.init_logger(self.temp_dir)
        second_logger = ProfilerLogger.get_logger()

        # 验证是同一个实例
        self.assertIs(first_logger, second_logger)
        # 验证 PathManager 没有被再次调用
        mock_path_manager.make_dir_safety.assert_not_called()
        mock_path_manager.check_directory_path_writeable.assert_not_called()

    def test_get_logger_should_raise_exception_when_not_initialized(self):
        """Test get_logger when logger not initialized."""
        with self.assertRaises(RuntimeError) as cm:
            ProfilerLogger.get_logger()
        self.assertEqual(str(cm.exception), "Logger not initialized. Call init_logger first.")

    def test_set_level_should_success_when_logger_initialized(self):
        """Test set_level with initialized logger."""
        with patch('mindspore.profiler.common.path_manager.PathManager'):
            ProfilerLogger.init_logger(self.temp_dir)
            ProfilerLogger.set_level(logging.DEBUG)

            logger = ProfilerLogger.get_logger()
            self.assertEqual(logger.level, logging.DEBUG)
            for handler in logger.handlers:
                self.assertEqual(handler.level, logging.DEBUG)

    def test_close_should_success_when_logger_initialized(self):
        """Test close with initialized logger."""
        with patch('mindspore.profiler.common.path_manager.PathManager'):
            ProfilerLogger.init_logger(self.temp_dir)
            logger = ProfilerLogger.get_logger()
            handler = logger.handlers[0]

            ProfilerLogger.close()

            # 验证 handler 被移除
            self.assertEqual(len(logger.handlers), 0)
            # 验证实例被重置
            self.assertIsNone(ProfilerLogger._instance)

    def test_close_should_not_raise_when_logger_not_initialized(self):
        """Test close when logger not initialized."""
        ProfilerLogger.close()  # 不应抛出异常

    def test_logger_should_handle_multiprocess_when_writing_logs(self):
        """Test log writing in multiple processes."""
        num_processes = 3
        test_messages = [f"Test message from process {i}" for i in range(num_processes)]

        # 创建多个进程写日志
        processes = []
        for i in range(num_processes):
            p = multiprocessing.Process(
                target=_write_logs_in_process,
                args=(self.temp_dir, test_messages[i])
            )
            processes.append(p)
            p.start()

        # 等待所有进程完成
        for p in processes:
            p.join()
            self.assertEqual(p.exitcode, 0)

        # 验证每个进程的日志文件
        log_dir = os.path.join(self.temp_dir, ProfilerLogger.DEFAULT_LOG_DIR)
        log_files = [f for f in os.listdir(log_dir) if f.startswith("profiler_") and f.endswith(".log")]

        # 验证日志文件数量
        self.assertEqual(len(log_files), num_processes)

        # 验证每个日志文件的内容
        found_messages = []
        for log_file in log_files:
            with open(os.path.join(log_dir, log_file), 'r', encoding='utf-8') as f:
                content = f.read()
                for msg in test_messages:
                    if msg in content:
                        found_messages.append(msg)
                        break

        # 验证所有消息都被写入
        self.assertEqual(len(found_messages), num_processes)
        for msg in test_messages:
            self.assertIn(msg, found_messages)

    def test_logger_should_handle_concurrent_writes_when_multiprocess(self):
        """Test concurrent log writing in multiple processes."""
        num_processes = 5
        messages_per_process = 100

        def _write_multiple_logs(output_dir: str, process_id: int):
            ProfilerLogger.init_logger(output_dir)
            logger = ProfilerLogger.get_logger()
            for i in range(messages_per_process):
                logger.info(f"Process {process_id} - Message {i}")
            ProfilerLogger.close()

        # 创建并启动进程
        processes = []
        for i in range(num_processes):
            p = multiprocessing.Process(
                target=_write_multiple_logs,
                args=(self.temp_dir, i)
            )
            processes.append(p)
            p.start()

        # 等待所有进程完成
        for p in processes:
            p.join()
            self.assertEqual(p.exitcode, 0)

        # 验证日志文件
        log_dir = os.path.join(self.temp_dir, ProfilerLogger.DEFAULT_LOG_DIR)
        log_files = [f for f in os.listdir(log_dir) if f.startswith("profiler_") and f.endswith(".log")]

        # 验证每个进程都创建了日志文件
        self.assertEqual(len(log_files), num_processes)

        # 验证每个日志文件的完整性
        total_messages = 0
        for log_file in log_files:
            with open(os.path.join(log_dir, log_file), 'r', encoding='utf-8') as f:
                content = f.readlines()
                total_messages += len([line for line in content if "Message" in line])

        # 验证总消息数
        expected_total = num_processes * messages_per_process
        self.assertEqual(total_messages, expected_total)

if __name__ == "__main__":
    unittest.main()
