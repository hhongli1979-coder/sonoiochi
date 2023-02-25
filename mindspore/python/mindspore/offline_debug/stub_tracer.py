import json
import traceback
from collections import defaultdict


class TraceRecorder:
    def __init__(self, trace_file_name) -> None:
        self.trace_file_name = "trace_record_" + trace_file_name + ".log"
        self.record_to = defaultdict(list)

    def gen_record(self, trace_list, record_len, invoke_func_name):
        assert record_len <= len(trace_list)
        trace_file = []
        trace_code = []
        for _ in range(record_len):
            file, code = trace_list.pop(-1).split("\n")[:-1]
            trace_file.append(file)
            trace_code.append(code)

        if invoke_func_name not in self.record_to:
            self.record_to[invoke_func_name] = {}

        trace_file_str = " <- ".join(trace_file)
        trace_code_str = " <- ".join(trace_code)
        if trace_code_str not in self.record_to[invoke_func_name]:
            self.record_to[invoke_func_name][trace_code_str] = defaultdict(int)

        self.record_to[invoke_func_name][trace_code_str][trace_file_str] += 1

    def dump(self):
        print("Dump trace record to ", self.trace_file_name)
        for k, v in self.record_to.items():
            self.record_to[k] = dict(sorted(v.items(), key=lambda x: sum(list(x[1].values())), reverse=True))
        with open(self.trace_file_name, "w") as f:
            f.write(json.dumps(self.record_to, indent=4))

    def __del__(self):
        self.dump()


class GlobalTracerDict(dict):
    def dump_trace(self):
        for v in self.values():
            v.dump()

    def __enter__(self):
        pass

    def __exit__(self, ptype, value, trace):
        self.dump_trace()


global_tracer_dict = GlobalTracerDict()


def record_trace(invoke_func_name=None, limit=6, record_len=None):
    out = traceback.format_list(traceback.extract_stack(limit=limit))
    out.pop(-1)  # ignore current func's stack
    invoke_func = out.pop(-1)
    if invoke_func_name is None:
        try:
            invoke_func_name = invoke_func.split("\n")[0].split("in ")[1]
        except Exception as e:
            print("Decode invokde func name from {} fail : {}, use default name `UnknownFunc`".format(invoke_func, e))
            invoke_func_name = "UnknownFunc"
    try:
        invoke_file_name = invoke_func.split("\n")[0].split("\", line ")[0].split("/")[-1].replace(".", "_")
    except Exception as e:
        print("Decode invokde file name from {} fail : {}, use default name `UnknownFile`".format(invoke_func, e))
        invoke_file_name = "UnknownFile"

    if invoke_file_name not in global_tracer_dict:
        global_tracer_dict[invoke_file_name] = TraceRecorder(invoke_file_name)
    if record_len is None:
        record_len = len(out)
    global_tracer_dict[invoke_file_name].gen_record(out, record_len, invoke_func_name)
