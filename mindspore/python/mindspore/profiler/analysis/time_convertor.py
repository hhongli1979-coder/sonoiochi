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
"""Time convertor"""
import os
from decimal import Decimal
from configparser import ConfigParser
from configparser import NoSectionError, NoOptionError

from mindspore.profiler.common.ascend_msprof_tool import MsprofTool
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.path_manager import PathManager


class TimeConvertor:
    """
    Time convertor class use to convert syscnt to timestamp

    The timeline is as follows:


                  boot                collect start       event
                    │                     │                │
     origin─────────┴─────────────────────┴────────────────┴─────────────►

           ────────────────────────────────
                    local_time_diff

                                          ──────────────────
                                        cntvct            syscnt


    boot: The point of events that occurred at the boot time of server
    collect start: The point of events that occurred at the profiler collect start time
    event: The point of events that occurred at the profiler record event time

    schematic:
    MindSpore profiler record event time is syscnt, we need to convert it to timestamp(us).
    First, we get the boot time(collectionTimeBegin and clockMonotonicRaw) and
    collect start time(cntvct and clock_monotonic_raw) from host_start.log,
    then we can calculate the local_time_diff = clock_monotonic_raw + (collectionTimeBegin - clockMonotonicRaw)
    Finally, we can get the profiler record absolute syscnt = syscnt - cntvct + local_time_diff, and convert
    it to timestamp(ns) by formula: timestamp(ns) = syscnt * 1000 / frequency, 1000 means convert ns to us.
    """

    HOST_START_LOG = "host_start.log"
    START_INFO = "start_info"
    MSPROF_INFO_SCRIPT_PATH = os.path.join(
        "tools",
        "profiler",
        "profiler_tool",
        "analysis",
        "interface",
        "get_msprof_info.py",
    )
    _msprof_profile_path = None
    _msprof_profile_host_path = None

    # multiplier
    US_TO_NS = 1000
    NS_TO_US = Decimal("1e-3")
    DECIMAL_PRECISION = Decimal("0.000")
    # parameters from msprof
    _freq = 100.0
    _cntvct = 0
    _clock_monotonic_raw = 0
    _collectionTimeBegin = 0
    _clockMonotonicRaw = 0
    _localtime_diff = 0
    _is_loaded = False

    @classmethod
    def set_paths(cls, msprof_profile_path: str, msprof_profile_host_path: str):
        """
        Set the msprof profile path and msprof profile host path.
        This method must be called before using other methods in this class.
        """
        if not msprof_profile_path or not msprof_profile_host_path:
            raise ValueError(
                "msprof_profile_path and msprof_profile_host_path must be provided"
            )

        cls._msprof_profile_path = msprof_profile_path
        cls._msprof_profile_host_path = msprof_profile_host_path

    @classmethod
    def convert_syscnt_to_timestamp_us(
        cls, syscnt: int, time_fmt: int = US_TO_NS
    ) -> Decimal:
        """
        Convert syscnt to timestamp(us)
        Args:
            syscnt: syscnt
            time_fmt: time format
        Returns:
            timestamp(us)
        """
        cls._load_parameters()

        timestamp_ns = Decimal(
            (syscnt - cls._cntvct) * cls.US_TO_NS / cls._freq
        ) + Decimal(cls._localtime_diff)

        timestamp_us = timestamp_ns * cls.NS_TO_US
        return timestamp_us.quantize(cls.DECIMAL_PRECISION)

    @classmethod
    def _load_parameters(cls):
        if not cls._is_loaded:
            cls._read_host_start_log()
            cls._read_start_info()
            cls._get_freq_from_msprof()
            cls._is_loaded = True

    @classmethod
    def _read_host_start_log(cls):
        """
        Read host_start.log and get clock_monotonic_raw and cntvct

        host_start.log format:
        [Host]
        clock_monotonic_raw = 1234567890
        cntvct = 1234567890
        cntvct_diff = 1234567890
        """
        start_log_path = os.path.join(cls._msprof_profile_host_path, cls.HOST_START_LOG)
        PathManager.check_input_file_path(start_log_path)

        cfg = ConfigParser()
        try:
            cfg.read(start_log_path)
        except Exception as e:
            raise ValueError(f"Error parsing host start log file: {e}")

        try:
            cls._clock_monotonic_raw = int(cfg.get("Host", "clock_monotonic_raw"))
            cls._cntvct = int(cfg.get("Host", "cntvct"))
        except NoSectionError:
            raise ValueError("'Host' section not found in host start log file")
        except NoOptionError as e:
            raise ValueError(f"Required option not found in host start log file: {e}")
        except ValueError as e:
            raise ValueError(f"Invalid data in host start log file: {e}")

        if cls._clock_monotonic_raw <= 0 or cls._cntvct <= 0:
            raise ValueError(
                "Invalid clock_monotonic_raw or cntvct value must be positive"
            )

    @classmethod
    def _read_start_info(cls):
        """
        Read start_info file and calculate localtime_diff.

        Raises:
            FileNotFoundError: If the start_info file is not found.
            ValueError: If required data is missing or invalid in the file.
            JSONDecodeError: If there's an error decoding the JSON file.
        """
        start_info_path = os.path.join(cls._msprof_profile_host_path, cls.START_INFO)

        info_data = FileManager.read_json_file(start_info_path)

        try:
            cls._collectionTimeBegin = int(
                info_data.get("collectionTimeBegin", 0)
            )  # us
            cls._clockMonotonicRaw = int(info_data.get("clockMonotonicRaw", 0))
        except ValueError as e:
            raise ValueError(f"Invalid data in start info file: {e}")

        if cls._collectionTimeBegin <= 0 or cls._clockMonotonicRaw <= 0:
            raise ValueError(
                "Invalid collectionTimeBegin or clockMonotonicRaw value must be positive"
            )

        cls._localtime_diff = cls._clock_monotonic_raw + (
            cls._collectionTimeBegin * cls.US_TO_NS - cls._clockMonotonicRaw
        )

    @classmethod
    def _get_freq_from_msprof(cls):
        """
        Get frequency from get_msprof_info.py script

        script return json information:
        {
            "data": {
                "host_info": {
                    "cpu_info": [{"Frequency": "100.0000"}]
                }
            }
        }
        """
        msprof_info = MsprofTool(cls._msprof_profile_path).get_msprof_info()
        if not msprof_info:
            raise RuntimeError("Failed to get msprof info")

        cpu_info = (
            msprof_info.get("data", {}).get("host_info", {}).get("cpu_info", [{}])[0]
        )

        try:
            freq = float(cpu_info.get("Frequency", cls._freq))
        except ValueError as e:
            raise ValueError(
                "Convert frequency to float failed, please check msprof information"
            ) from e

        if freq <= 0.0:
            raise ValueError("Frequency is invalid, please check msprof info")
        cls._freq = freq
