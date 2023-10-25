import os
import sys
import re
from pathlib import Path
from typing import List

# version: deal kernel function success

MINDSPORE_ROOT = Path("/home/panzh/mindspore/")

affected_macro = {
    "AICPU_LOGE(",
    "AICPU_LOGI",
    "AICPU_LOGW",
    "AICPU_LOGD",
    "AICPU_CHK_STATUS_RET",
    "AICPU_CHECK_NULLPTR_VOID",
    "AICPU_CHECK_FALSE",
    "AICPU_CHECK_NULLPTR"
}

affected_folders = [
    "mindspore/ccsrc/plugin/device/ascend/kernel/aicpu/aicpu_ops",
    #"mindspore/ccsrc/plugin/device/ascend/kernel/aicpu/aicpu_ops/environ",
    #"mindspore/ccsrc/plugin/device/ascend/kernel/aicpu/aicpu_ops/replay_buffer",
]

    
def sig_add_arg(sig:str, new_arg:str):
    arg_start = sig.find('(') + 1
    arg_end = sig.find(')') -1
    arg_sep = sig.find(',')
    if arg_sep != -1 or arg_start < arg_end: # original func has input' 
        new_arg += ', '
    return sig[:arg_start] + new_arg + sig[arg_start:]

ACTIVE = 0
DEACTIVE = 1
PENDING = 2
class CppProcessor:
    def __init__(self, filename):
        self.state = DEACTIVE
        self.state_table = []
        self.file = open(filename).readlines()
        self.filename = filename
        self.kernel_names = {"KernelBase", "CpuKernel"}#get_kernel_class_name(filename)
        self.proc_indicator = 0
        self.result = [self.file[0]]
        self.last_signature = None
        self.funcs_need_workspaceinfo = set()
        self.header_file = None
    
    def need_adapt_macro(self)->bool: # if log macro is used
        for macro in affected_macro:
            if macro in self.file[self.proc_indicator]:
                return True
        return False

    def adapt_macro(self):
        line = self.result[-1]
        workspace_info = "workspace_info_" if self.state == ACTIVE else "workspace_info"
        for macro in affected_macro:
            macro_start = line.find(macro)
            if macro_start == -1:
                continue
            idx = line.find('(', macro_start)
            line = f"{line[:idx+1]}{workspace_info}, {line[idx+1:]}"
            line = f"{line[:macro_start]}CUST_{line[macro_start:]}"
        self.result[-1] = line

    def check_workspaceinfo(self):
        if self.state == DEACTIVE: # non-kernel funcion, add workspace_info as function argument
            last_signature = self.file[self.last_signature]
            arg_list_start = last_signature.find('(')
            func_name = last_signature[:arg_list_start].split()[-1]
            func_name = func_name if '::' not in func_name else func_name.split('::')[-1]
            self.funcs_need_workspaceinfo.add(func_name)
            #new_signature = sig_add_arg(last_signature, "const WorkspaceInfo &workspace_info")
            #self.result[self.last_signature] = new_signature

    
    def is_kernel_class(self, classname):
        if classname in self.kernel_names:
            return True
        if self.filename.is_dir():
            print("Invalid filename:", self.filename)
        dir = self.filename.parent
        stem = self.filename.stem
        header = dir / (stem + '.h')
        if not header.is_file():
            print("header file not found:", header)
        self.header_file = header
        with open(header, 'r') as f:
            for line in f:
                if any('public ' + kernel_name in line for kernel_name in self.kernel_names):
                    if line.split(':')[0].strip().split()[1] == classname:
                        self.kernel_names.add(classname)
                        return True
        return False

    def update_state(self):
        '''
        ACTIVE if in a kernel function.
        '''
        line = self.file[self.proc_indicator]
        if not line.strip():
            return
        if line[0] != ' ' and\
           '(' in line: # start of a function, not a namespace or class
           self.last_signature = self.proc_indicator
           p = r"(\w+)::\w+\("
           match = re.search(p, line)
           if match:
               classname = match.group(1)
           else:
               return
           if self.is_kernel_class(classname):
               self.state = ACTIVE
        elif line[0] == '}' and self.state == ACTIVE:
            self.state = DEACTIVE


    def add_workspace_input(self):
        '''
        For each function with added workspace_info argument, add workspace_info as input at each function use
        '''
        for line_num, line in enumerate(self.result):
            workspace_info = 'workspace_info_' if self.state_table[line_num-1] == ACTIVE else 'workspace_info'
            for func in self.funcs_need_workspaceinfo:
                p = f' {func}('
                if p in line and line[0] == ' ': # not function definition
                    new_sig = sig_add_arg(line, workspace_info)
                    self.result[line_num] = new_sig

    def modify_sig(self):
        def modify_sig_in_file(file):
            for line_num, line in enumerate(file):
                for func in self.funcs_need_workspaceinfo:
                    if line[0] != ' ' and func+'(' in line:
                        new_sig = sig_add_arg(line, "const WorkspaceInfo &workspace_info")
                        file[line_num] = new_sig
                        break
            return file
        self.result = modify_sig_in_file(self.result)
        with open(self.header_file, 'r') as f:
            header_file = f.readlines()
        with open(self.header_file, 'w') as f:
            f.writelines(modify_sig_in_file(header_file))

    def post_process(self):
        self.modify_sig()
        self.add_workspace_input()

    def process(self):
        if self.proc_indicator == len(self.file) - 1:
            self.post_process()
            with open(self.filename, 'w') as f:
                f.writelines(self.result)
            return
        self.update_state()
        if self.need_adapt_macro():
            self.check_workspaceinfo()
            self.adapt_macro()
        self.step()
        self.process()

    def step(self):
        self.state_table.append(self.state)
        self.proc_indicator += 1
        self.result.append(self.file[self.proc_indicator])


for folder in affected_folders:
    folder_path = MINDSPORE_ROOT / folder
    for file in folder_path.iterdir():
        if file.is_dir(): # avoid utils/inc folders, cause cust_log can only be used in kernels
            continue
        if file.suffix not in ['.cc']:
            continue
        '''
        if file.stem != "fifo_replay_buffer":
            continue
        '''
        proccesor = CppProcessor(file)
        proccesor.process()
