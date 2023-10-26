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

affected_macro_new_kernel = {
    "KERNEL_LOG_DEBUG",
    "KERNEL_LOG_INFO",
    "KERNEL_LOG_WARN",
    "KERNEL_LOG_ERROR",
    "KERNEL_CHECK_NULLPTR_VOID",
    "KERNEL_CHECK_FALSE",
    "KERNEL_CHECK_NULLPTR",
    "KERNEL_CHECK_ASSIGN_64S_MULTI",
    "KERNEL_CHECK_FALSE_VOID",
    "KERNEL_HANDLE_ERROR"
}

affected_folders_new_kernel = [
    "mindspore/ccsrc/plugin/device/ascend/kernel/aicpu/aicpu_ops/cpu_kernel/ms_kernel"
]


    
def sig_add_arg(sig:str, func:str, new_arg:str):
    #arg_start = sig.find('(') + 1
    #arg_end = sig.find(')') -1
    #arg_sep = sig.find(',')
    #if (arg_sep != -1 and (arg_end < 0 or arg_sep < arg_end)) or arg_start < arg_end: # original func has input' 
    p = '\W'+func+'(<[^>]+>)?\('
    arg_start = re.search(p, sig).span()[1] - 1
    if arg_start != len(sig) - 1 and sig[arg_start+1] != ')':
        new_arg += ', '
    return sig[:arg_start+1] + new_arg + sig[arg_start+1:]

MARK_NOT_FUNC = -1
class FuncProcessor:
    def __init__(self):
        self.marks = []
        self.func_counter = 0
        self.mark = MARK_NOT_FUNC

    def get_parent_func_sig(self, line:int) -> int:
        parent_mark = self.marks[line]
        return self.marks.index(parent_mark)

    def reg_func(self):
        self.mark = self.func_counter
        self.func_counter += 1

    def end_func(self):
        self.mark = MARK_NOT_FUNC

    def step(self):
        self.marks.append(self.mark)

ACTIVE = 0
DEACTIVE = 1
PENDING = 2
class CppProcessor:
    def __init__(self, filename):
        self.state = DEACTIVE
        self.state_table = []
        self.file = open(filename).readlines()
        self.filename = filename
        self.kernel_names = {"KernelBase", "CpuKernel"}
        self.proc_indicator = 0
        self.result = [self.file[0]]
        self.last_signature = None
        self.funcs_need_workspaceinfo = set()
        self.header_file = self.get_header_file(filename)
        self.func_processor = FuncProcessor()

        # var to change in child_class
        self.affected_macro = affected_macro
        self.workspaceinfo_when_active = "workspace_info_"
        self.workspaceinfo_when_deactive = "workspace_info"
        self.param_to_get_workspace = "const WorkspaceInfo &workspace_info"
        self.arg_to_get_workspace = "workspace_info"
    
    def need_adapt_macro(self)->bool: # if log macro is used
        for macro in self.affected_macro:
            if macro in self.file[self.proc_indicator] and 'CUST_'+macro not in self.file[self.proc_indicator]:
                return True
        return False

    def get_workspace_info(self, state):
        return self.workspaceinfo_when_active if state == ACTIVE else self.workspaceinfo_when_deactive

    def adapt_macro(self):
        line = self.result[-1]
        workspace_info = self.get_workspace_info(self.state)
        for macro in self.affected_macro:
            macro_start = line.find(macro)
            if macro_start == -1:
                continue
            idx = line.find('(', macro_start)
            line = f"{line[:idx+1]}{workspace_info}, {line[idx+1:]}"
            line = f"{line[:macro_start]}CUST_{line[macro_start:]}"
        self.result[-1] = line

    def reg_funcs_need_workspaceinfo(self):
        '''
        If workspaceinfo not available, modify function signature in post-process
        '''
        if self.state == DEACTIVE: 
            last_signature = self.file[self.last_signature]
            arg_list_start = last_signature.find('(')
            func_name = last_signature[:arg_list_start].split()[-1]
            func_name = func_name if '::' not in func_name else func_name.split('::')[-1]
            self.funcs_need_workspaceinfo.add(func_name)
    
    def get_header_file(self, filename):
        if filename.is_dir():
            print("Invalid filename:", filename)
            return None
        dir = filename.parent
        stem = filename.stem
        header = dir / (stem + '.h')
        if not header.is_file():
            print("header file not found:", header)
            return None
        return header

    def is_kernel_class(self, classname):
        if classname in self.kernel_names:
            return True
        if self.header_file:
            with open(self.header_file, 'r') as f:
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
        if line[0] != ' ' and '(' in line: # start of a function, not a namespace or class
           self.last_signature = self.proc_indicator
           self.func_processor.reg_func()
           p = r"(\w+)::\w+\("
           match = re.search(p, line)
           if match:
            classname = match.group(1)
            if self.is_kernel_class(classname):
                self.state = ACTIVE
        elif line[0] == '}' and self.state == ACTIVE:
            self.state = DEACTIVE
            self.func_processor.end_func()

    def parent_func_sig_valid(self, line, arg):
        '''Check if parent func provide used arg'''
        sig_line = self.func_processor.get_parent_func_sig(line)
        while sig_line < len(self.result):
            sig = self.result[sig_line]
            if arg+',' in sig or arg+')' in sig:
                return True
            if '{' in sig:
                break
            sig_line += 1
        return False

    def add_workspace_at_call(self):
        '''
        For each function with added workspace_info argument, add workspace_info as input at each function call
        '''
        all_func_sig_valid = True
        funcs_need_workspaceinfo_new = set()
        for line_num, line in enumerate(self.result):
            #arg_to_get_workspace = self.arg_to_get_workspace
            for func in self.funcs_need_workspaceinfo:
                p = '\W'+func+'(<[^>]+>)?\('
                match = re.search(p, line)
                if match and line[0] == ' ': # not function definition
                    new_sig = sig_add_arg(line, func, self.arg_to_get_workspace)
                    self.result[line_num] = new_sig
                    if not self.parent_func_sig_valid(line_num, self.arg_to_get_workspace):
                        all_func_sig_valid = False
                        parent_func_sig = self.result[self.func_processor.get_parent_func_sig(line_num)]
                        arg_list_start = parent_func_sig.find('(')
                        func_name = parent_func_sig[:arg_list_start].split()[-1]
                        func_name = func_name if '::' not in func_name else func_name.split('::')[-1]
                        funcs_need_workspaceinfo_new.add(func_name)
        return all_func_sig_valid, funcs_need_workspaceinfo_new


    def modify_sig(self):
        def modify_sig_in_file(file, is_header=False):
            for line_num, line in enumerate(file):
                for func in self.funcs_need_workspaceinfo:
                    if (is_header or line[0] != ' ') and re.search(r"[ :]" + func + "\(", line):
                        arg = self.param_to_get_workspace
                        if line[0] == '#':
                            arg = arg.split()[-1]
                            arg = arg[1:] if arg[0] == '&' else arg
                        new_sig = sig_add_arg(line, func, arg)
                        file[line_num] = new_sig
                        break
            return file
        self.result = modify_sig_in_file(self.result) # process .cc file
        if self.header_file:
            with open(self.header_file, 'r') as f: # process .h file
                header_file = f.readlines()
            with open(self.header_file, 'w') as f:
                f.writelines(modify_sig_in_file(header_file, True))

    def post_process(self):
        post_process_done = False
        while not post_process_done:
            self.modify_sig()
            post_process_done, funcs_need_workspace_new = self.add_workspace_at_call()
            self.funcs_need_workspaceinfo = funcs_need_workspace_new

    def process(self):
        if self.proc_indicator == len(self.file) - 1:
            self.post_process()
            with open(self.filename, 'w') as f:
                f.writelines(self.result)
            return
        self.update_state()
        if self.need_adapt_macro():
            self.reg_funcs_need_workspaceinfo()
            self.adapt_macro()
        self.step()
        self.process()

    def step(self):
        self.state_table.append(self.state)
        self.proc_indicator += 1
        self.func_processor.step()
        self.result.append(self.file[self.proc_indicator])


class CppProcessorNewKernel(CppProcessor):
    def __init__(self, filename):
        super().__init__(filename)
        self.affected_macro = affected_macro_new_kernel
        self.workspaceinfo_when_active = "ctx.GetWorkspaceInfo()"
        self.workspaceinfo_when_deactive = self.workspaceinfo_when_active
        self.param_to_get_workspace = "const CpuKernelContext &ctx"
        self.arg_to_get_workspace = "ctx"

    def update_state(self):
        '''
        ACTIVE if ctx available
        '''
        line = self.file[self.proc_indicator]
        if not line.strip():
            return
        start_of_function = lambda line: line[0] != ' ' and '(' in line
        start_of_macro = lambda line: line[0] == '#' and line.rstrip()[-1] == '\\'
        end_of_function = lambda line: line[0] == '}'
        def end_of_macro(line_num):
            if line_num == 0:
                return False
            line = self.file[line_num].rstrip()
            last_line = self.file[line_num-1].rstrip()
            if not line or not last_line:
                return False
            return line[-1] != '\\' and last_line[-1] == '\\'

        if start_of_function(line) or start_of_macro(line): # start of a function, not a namespace or class
            self.func_processor.reg_func()
            self.last_signature = self.proc_indicator
            line_num = self.proc_indicator
            while line_num < len(self.file) :
                sig_line = self.file[line_num]
                if 'ctx' in sig_line:
                    self.state = ACTIVE
                    self.workspaceinfo_when_active = "ctx.GetWorkspaceInfo()"
                    break
                elif 'CTX' in sig_line:
                    self.state = ACTIVE
                    self.workspaceinfo_when_active = "CTX.GetWorkspaceInfo()"
                    break
                if '}' in sig_line: # end of sig
                    break
                line_num += 1
        elif (end_of_function(line) or end_of_macro(self.proc_indicator)) and self.state == ACTIVE:
            self.state = DEACTIVE
            self.func_processor.end_func()


affected_folders = affected_folders_new_kernel
Processor = CppProcessorNewKernel
#Processor = CppProcessor

for folder in affected_folders:
    folder_path = MINDSPORE_ROOT / folder
    for file in folder_path.iterdir():
        if file.is_dir(): # avoid utils/inc folders, cause cust_log can only be used in kernels
            continue
        if file.suffix not in ['.cc']:
            continue
        if file.stem in "sparse_concat":
            continue
        '''
        if file.stem != "fft_with_size":
            continue
        '''
        proccesor = Processor(file)
        proccesor.process()
