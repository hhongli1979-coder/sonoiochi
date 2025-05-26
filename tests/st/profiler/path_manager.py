# Copyright 2024 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Path manager operation"""
import os
import shutil


class PathManager:
    """
        A utility class for managing file system paths.
    """
    DATA_DIR_AUTHORITY = 0o750

    @classmethod
    def remove_path_safety(cls, path: str):
        """Safely removes a file or directory at the given path."""
        if not os.path.exists(path):
            return
        base_name = os.path.basename(path)
        msg = f"Failed to remove path: {base_name}"
        cls.check_path_writeable(path)
        if os.path.islink(path):
            raise RuntimeError(msg)
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
            except Exception as err:
                raise RuntimeError(msg) from err

    @classmethod
    def make_dir_safety(cls, path: str):
        """Safely creates a directory at the given path."""
        base_name = os.path.basename(path)
        msg = f"Failed to make directory: {base_name}"
        if os.path.islink(path):
            raise RuntimeError(msg)
        if os.path.exists(path):
            return
        try:
            os.makedirs(path, mode=cls.DATA_DIR_AUTHORITY)
        except Exception as err:
            raise RuntimeError(msg) from err

    @classmethod
    def get_realpath(cls, path: str) -> str:
        """Returns the absolute path of the given path, ensuring it is not a symbolic link."""
        if os.path.islink(path):
            msg = "Invalid input path which is a soft link."
            raise RuntimeError(msg)
        return os.path.abspath(path)

    @classmethod
    def check_path_writeable(cls, path):
        """Checks if the given path is writable and not a symbolic link."""
        if os.path.islink(path):
            msg = "Invalid path which is a soft link."
            raise RuntimeError(msg)
        base_name = os.path.basename(path)
        if not os.access(path, os.W_OK):
            msg = f"The path permission check failed: {base_name}"
            raise RuntimeError(msg)
