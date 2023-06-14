import os
import platform
from subprocess import CalledProcessError
from subprocess import Popen, PIPE
import json
from json.decoder import JSONDecodeError
import pandas as pd
import mindspore as ms
from mindspore import log as logger
from mindspore.communication import get_rank


class AscendMsprofExporter:
    """
    msprof exporter. export cann edge profiling data.

    args:
        prof_root_dir: the root path of PROF_* files

    files under prof_root_dir is like:
        profiler/PROF_*/device_{id}/data/xxx
        profiler/PROF_*/host/data/xxx
        ...

    usage:
        >> ms_exporter = AscendMsprofExporter("path/to/profiler/data")
        >> ms_exporter.export()
    """

    NULL_INFO = ""
    CSV_HEAD_MODEL_ID = "Model ID"
    CSV_HEAD_ITER_ID = "Iteration ID"
    OUTPUT_PREFIX = "PROF"
    ITEM_MODEL = "models"
    ITEM_ITER = "iterations"
    SUMMARY_DIR = "summary"
    STEP_TRACE_MK = "step_trace"
    OP_SUMMARY_MK = "op_summary"
    OP_STATISTIC_MK = "op_statistic"
    DEVICE_MK = "device"
    MSPROF_CMD = "msprof"
    INFO_PREFIX = "info.json"
    INFO_FILE_LEN = 3
    RANK_ID = "rank_id"
    DEV_INFO = "DeviceInfo"
    DEV_INDEX = 0
    DEV_ID = "id"
    ASCEND_PATH = "/usr/local/Ascend/ascend-toolkit/latest/{}-{}/bin/"
    HIAI_PATH = "/usr/local/Ascend/latest/tools/profiler/bin/"

    def __init__(self, prof_root_dir: str) -> None:
        self.prof_root_dir = prof_root_dir
        self._prof_paths = []
        self._output_path = None
        self._check_msprof_env()
        self._init_output_path()
    
    def parse(self, output: str):
        """output is the path of PROF directory or PROF_*/device_{id} directory"""
        parse_cmd = ["msprof", "--parse=on", "--output={}".format(output)]
        outs, errors = self._run_msprof_cmd(parse_cmd)
        logger.info(outs)
        if errors != self.NULL_INFO:
            raise RuntimeError(errors)
    
    def query(self, output: str):
        """output is the path of PROF directory or PROF_*/device_{id} directory"""
        query_cmd = ["msprof", "--query=on", "--output={}".format(output)]
        outs, errors = self._run_msprof_cmd(query_cmd)
        logger.info(outs)
        if errors != self.NULL_INFO:
            raise RuntimeError(errors)
    
    def export(self, is_parse: bool = False):
        """is_parse: whether parse the profiling data before export or not"""
        if self._output_path is None:
            raise FileNotFoundError("Do not found valid profiling directory")
        if is_parse:
            self.parse(self._output_path)
        trace_file = self._get_device_trace_file(self._output_path)

        self._export_one_device(self._output_path, trace_file)
        self._check_export_files(self._output_path, trace_file)
    
    def _get_model_iter_ids(self, trace_file: str):
        df = pd.read_csv(trace_file)
        model_ids = df[self.CSV_HEAD_MODEL_ID]
        iter_ids = df[self.CSV_HEAD_ITER_ID]

        return model_ids, iter_ids

    def _check_export_files(self, device_path: str, trace_file: str):
        summary_path = os.path.join(device_path, self.SUMMARY_DIR)
    
        if not os.path.isdir(summary_path):
            raise RuntimeError("Path {} is not a existing directory.".format(summary_path))

        sumary_filess = os.listdir(summary_path)

        dev_id = ms.get_context("device_id")
        model_ids, iter_ids = self._get_model_iter_ids(trace_file)

        op_summary = set()
        op_statistic = set()

        for summary_file in sumary_filess:
            if summary_file.startswith(self.OP_SUMMARY_MK):
                op_summary.add(summary_file)
            elif summary_file.startswith(self.OP_STATISTIC_MK):
                op_statistic.add(summary_file)

        for model_id, iter_id in zip(model_ids, iter_ids):
            tag = "_{}_{}_{}.csv".format(dev_id, model_id, iter_id)
            op_sum_file = self.OP_SUMMARY_MK + tag
            op_sta_file = self.OP_STATISTIC_MK + tag
            if op_sum_file not in op_summary:
                logger.warning("Do not found {} file.".format(op_sum_file))
            if op_sta_file not in op_statistic:
                logger.warning("Do not found {} file.".format(op_sta_file))
        
        logger.info("Check op files finish!")
    
    def _export_one_device(self, device: str, trace_file: str):
        """export all the data under device directory"""
        model_ids, iter_ids = self._get_model_iter_ids(trace_file)

        for model_id, iter_id in zip(model_ids, iter_ids):
            self.export_single(device, model_id, iter_id)
    
    def _get_device_trace_file(self, device_path: str):
        """search the step trace csv file under device directory"""

        summary_path = os.path.join(device_path, self.SUMMARY_DIR)

        if not os.path.exists(summary_path):
            self.export_default(device_path)

        if not os.path.isdir(summary_path):
            msg = "Path {} is not a existing directory. Make sure there is valid profiling data directory!".format(summary_path)
            raise FileNotFoundError(msg)
        
        summary_files = os.listdir(summary_path)

        step_trace_file = None

        for loc_file in summary_files:
            if loc_file.startswith(self.STEP_TRACE_MK):
                step_trace_file = os.path.join(summary_path, loc_file)
        
        if step_trace_file is None:
            msg = "Do not found step trace csv file in {}. Try enable is_parse and make sure the model is" \
                  "trained in GRAPH_MODE.".format(self._output_path)
            raise FileNotFoundError(msg)
        
        return step_trace_file
    
    @staticmethod
    def _run_msprof_cmd(cmd: list):
        """run msprof tool shell command"""
        try:
            proc = Popen(cmd, stdout=PIPE, stderr=PIPE, text=True)
            outs, errs = proc.communicate()
        except (FileNotFoundError, PermissionError, CalledProcessError) as err:
            msg = "{} command not found! make sure it has added to the path.".format(cmd[0])
            raise RuntimeError(msg)
        finally:
            pass

        return outs, errs

    def _check_msprof_env(self):
        """check the existence of msprof binary tool"""
        msprof_cmd = ["which", self.MSPROF_CMD]
        outs, errors = self._run_msprof_cmd(msprof_cmd)
        if outs != self.NULL_INFO:
            return
        
        logger.warning("Do not find msprof cmd, search in default CANN package...")

        machine = platform.machine().lower()
        system = platform.system().lower()
        self.ASCEND_PATH = self.ASCEND_PATH.format(machine, system)

        is_find = self._search_and_add(self.ASCEND_PATH)

        if not is_find:
            is_find = self._search_and_add(self.HIAI_PATH)
        
        if not is_find:
            raise FileNotFoundError("Do not found msprof cmd!")
        
    def _search_and_add(self, path: str):
        find = False
        if os.path.isdir(path):
            files = os.listdir(path)
            if self.MSPROF_CMD in files:
                envs = os.environ.copy()
                envs["PATH"] = path + ":" + envs["PATH"]
                os.environ.update(envs)
                logger.info("Add {} to PATH.".format(path))
                find = True
        else:
            msg = "Do not found msprof in CANN package {}".format(path)
            logger.warning(msg)
        return find
    
    def _init_output_path(self):
        """find all the directories start with PROF"""
        self._prof_paths = []
        
        if not os.path.isdir(self.prof_root_dir):
            msg = "Path {} is not a existing directory.".format(self.prof_root_dir)
            raise RuntimeError(msg)
        
        for loc_root, loc_dirs, loc_files in os.walk(self.prof_root_dir):
            for loc_dir in loc_dirs:
                if loc_dir.startswith(self.OUTPUT_PREFIX):
                    prof_path = os.path.join(loc_root, loc_dir)
                    self._prof_paths.append(prof_path)
        
        if len(self._prof_paths) == 0:
            msg = "Do not found profiling data. Make sure there are directories start with PROF."
            raise FileNotFoundError(msg)
        
        # consider there may exists old PROF data, new PROF data have higher priority.
        self._prof_paths.sort()               # sort by created time
        
        for prof_path in self._prof_paths:
            device_path = self._search_by_rank_id(prof_path)
            if device_path is not None:
                self._output_path = device_path
        
    def _search_by_rank_id(self, prof_path: str):
        """search valid device path through rank_id"""
        device_paths = []

        if not os.path.isdir(prof_path):
            msg = "Path {} is not a directory.".format(prof_path)
            raise RuntimeError(msg)
        
        devices = os.listdir(prof_path)
        for device in devices:
            if not device.startswith(self.DEVICE_MK):
                continue
            dev_path = os.path.join(prof_path, device)
            device_paths.append(dev_path)
        
        # search by rank id
        find_device_path = None
        rank_id = None

        try:
            rank_id = get_rank()
        except RuntimeError as err:
            if os.getenv("RANK_ID") is not None:
                rank_id = int(os.getenv("RANK_ID"))
        finally:
            pass

        if rank_id is None:
            logger.warning("Do not get environment rank_id, use device id instead.")
            rank_id = ms.get_context("device_id")
        
        for dev_path in device_paths:
            if not os.path.isdir(dev_path):
                continue
            files = os.listdir(dev_path)
            for loc_file in files:
                file_rank_id = self._get_file_rank_id(dev_path, loc_file)
                if file_rank_id == rank_id:
                    find_device_path = dev_path
        
        return find_device_path
    
    def _get_file_rank_id(self, dev_path: str, info_file: str):
        """get rank_id from info.json.{device_id} file"""
        info_file_split = info_file.split(".")
        rank_id = -1

        if len(info_file_split) != self.INFO_FILE_LEN or not info_file.startswith(self.INFO_PREFIX):
            return rank_id
        
        info_dict = {}

        info_file_path = os.path.join(dev_path, info_file)
        try:
            with open(info_file_path, "r") as f:
                info_dict = json.load(f)
        except (JSONDecodeError, FileNotFoundError, TypeError) as err:
            logger.warning(err)
        finally:
            pass

        if info_dict.get(self.RANK_ID, None) is None:
            msg = "There is not rank_id key in file {}".format(info_file_path)
            logger.warning(msg)
        else:
            rank_id = info_dict.get(self.RANK_ID)
        
        if rank_id != -1:
            return rank_id
        
        logger.warning("Do not find valid rank_id in {} file!".format(info_file_path))

        if info_dict.get(self.DEV_INFO, None) is None:
            return rank_id
    
        dev_info = info_dict.get(self.DEV_INFO)
        dev_id = dev_info[self.DEV_INDEX].get(self.DEV_ID)

        return dev_id
    
    def export_default(self, output: str):
        """export with default params"""
        export_cmd = ["msprof", "--export=on", "--output={}".format(output)]
        outs, errors = self._run_msprof_cmd(export_cmd)
        logger.info(outs)
        if errors != self.NULL_INFO:
            raise RuntimeError(errors)
        
    def export_single(self, output: str, model_id: int, iteration_id: int):
        """export with model-id & iteration_id"""
        arg_out = "--output={}".format(output)
        arg_mod_id = "--model-id={}".format(model_id)
        arg_iter_id = "--iteration-id={}".format(iteration_id)

        export_cmd = ["msprof", "--export=on", arg_out, arg_mod_id, arg_iter_id]
        outs, errors = self._run_msprof_cmd(export_cmd)
        logger.info(outs)
        if errors != self.NULL_INFO:
            raise RuntimeError(errors)
