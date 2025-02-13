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

import subprocess
import tempfile
import pytest
import time
import math
import os
import glob
import csv
import re
import shutil
from mindspore._c_expression import MSContext

current_dir=os.path.dirname(os.path.realpath(__file__))

def cmd(command: list):
    '''执行命令行命令，请注意：shell=False，如果要执行复杂命令，将其设置为True'''
    print(command)
    lines = []
    proc = subprocess.Popen(command, shell=False, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    for line in out.splitlines():
        lines.append(line.decode("ascii"))
    print("ERROR:", err)
    print("OUT:", out)
    return lines

def is_numeric_string(s):
    '''检查字符串是否为数值,包括整数和浮点数'''
    pattern = r'^[-+]?\d+(\.\d+)?$'
    return re.match(pattern, s) is not None

def run(run_case: str, check_content: list, check_fields: list):
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 生成profling文件
        application_str = "pytest -s -v {0}/{1}".format(current_dir, run_case)
        application_cmd_str =  'echo "{0}" > {1}/run.sh && chmod a+x {2}/run.sh'.format(application_str, tmpdir, tmpdir)
        cmd(application_cmd_str)
        cmd_str = 'msprof --application="{0}/run.sh" --runtime-api=on --task-time=l1 --output="{1}" | grep "{2}"'.format(tmpdir, tmpdir, "Data is saved in")
        msprof_result = cmd(cmd_str)
        assert len(msprof_result) > 0, "没用生成profiling数据"

        # 2. 检查是否生成 op_summary_xxx.csv 文件
        data_dir=str(msprof_result[0]).split("Data is saved in")[-1].strip()
        out_dir="{0}/{1}".format(data_dir, "mindstudio_profiler_output")
        op_summary_find = cmd("ls -rt {0} | grep {1}".format(out_dir, "op_summary"))
        assert len(op_summary_find) > 0, "没用生成 'op_summary_xx.csv' 文件"
        op_summary_file = "{0}/{1}".format(out_dir, str(op_summary_find[0]).strip())
        print("op_summary_file:", op_summary_file)

        # 3. 检查是否包含某算子，比如 "GatherF16Int32Tactic"
        for key in check_content:
            ret = cmd('grep "{0}" -r {1}'.format(key, op_summary_file))
            assert len(ret) > 0, "没用发现'{0}'".format(key)
        
        # 4. 检查每一行，某些列为非0数值
        fields: list = []
        with open(op_summary_file, "r") as file_:
            fields = file_.readline().split(",")
        fileHandler=open  (op_summary_file,  "r")
        lines=fileHandler.readlines()
        for i in range(1, len(lines)):
            values = lines[i].split(",")
            for field in check_fields:
                index = fields.index(field)
                assert is_numeric_string(values[index]) and not math.isclose(float(values[index]), 0.0), "第{0}行, 字段'{1}'内容不是非0数值！".format(i, field)

def run_prof(run_case: str, op_name:str, check_input_dtype: str, check_value_field: str, check_task_type: str):
    '''执行msprof 收集算子profiling数据，并判断指定字段，是否采集到数据'''
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 生成profling文件
        application_str: str = 'pytest -s -v {0}/{1}\n'.format(current_dir, run_case)
        # application_cmd_str =  'echo "{0}" > {1}/run.sh && chmod a+x {2}/run.sh'.format(application_str, tmpdir, tmpdir)
        run_file = '{0}/run.sh'.format(tmpdir)
        with open(run_file, 'w') as file:
            file.write(application_str)
        os.chmod(run_file, 0o755)
        cmd_str_t = ['msprof', '--application={0}/run.sh'.format(tmpdir), '--runtime-api=on', '--task-time=l1', '--output={0}'.format(tmpdir)]
        cmd(cmd_str_t)
        find_op_summary = glob.glob(f"{tmpdir}/*PROF*/mindstudio_profiler_output/op_summary*")
        print("find_op_summary:", find_op_summary)
        assert len(find_op_summary) > 0, "没用生成op_summary数据"

        # 2. 检查op_summary 中，某算子的某个字段是否数值
        check_op_summary=False
        with open(find_op_summary[0], mode='r', encoding='utf-8') as file:
            csv_reader = csv.DictReader(file) 
            for row in csv_reader:
                print("Op Name:", row["Op Name"], ", Input Data Types:", row["Input Data Types"], ", {0}:".format(check_value_field),  row[check_value_field])
                print(op_name in row["Op Name"], check_input_dtype in row["Input Data Types"], is_numeric_string(row[check_value_field]), not math.isclose(float(row[check_value_field]), 0.0))
                if op_name in row["Op Name"] and check_input_dtype in row["Input Data Types"] and is_numeric_string(row[check_value_field]) and not math.isclose(float(row[check_value_field]), 0.0) and check_task_type in row["Task Type"]:
                    check_op_summary=True
        if check_op_summary is False:
            copy_out =  os.path.join(os.path.dirname(tmpdir) , str(find_op_summary[0]).replace('/', '_').replace('\\', '_'))
            shutil.copy(find_op_summary[0], copy_out)
            print("op_summary copy out: ", copy_out)

        assert check_op_summary, "op_summary_xx.csv 生成内容不符合预期"

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_msprof_vec_gather():
    run_case="test_gather_op.py"
    op_name="Gather"
    check_input_dtype="DT_BF16"
    check_value_field="aiv_time(us)"
    check_task_type="AI_CORE"
    if MSContext.get_instance().get_ascend_soc_version() == "ascend310p":
        check_input_dtype="FLOAT16_"
        check_value_field="aicore_time(us)"
    run_prof(run_case, op_name, check_input_dtype, check_value_field, check_task_type)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
def test_msprof_cube_matmul():
    run_case="test_matmul.py::test_matmul_m_4096_4096_False_True_float16_nz_input"
    op_name="MatMul"
    check_input_dtype="FLOAT16"
    check_value_field="aicore_time(us)"
    check_task_type="AI_CORE"
    run_prof(run_case, op_name, check_input_dtype, check_value_field, check_task_type)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
def test_msprof_task_type():
    run_case="test_paged_attention.py::test_paged_attention_fd_long"
    op_name="PagedAttention"
    check_input_dtype="FLOAT16"
    check_value_field="Task Duration(us)"
    check_task_type="MIX_AIC"
    run_prof(run_case, op_name, check_input_dtype, check_value_field, check_task_type)
