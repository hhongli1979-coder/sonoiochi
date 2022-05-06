# Copyright 2022 Huawei Technologies Co., Ltd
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
import math
import time


class SnapShot:
    def __init__(self):
        self.func_ncalls = dict()  # A dict of func_name: number_of_calls
        self.func_call_time = dict()  # A dict of (func_name, nth_call): (entry_time, exit_time)

    def reset(self):
        self.__init__()

    def dump(self):
        result = dict()
        for func, ncalls in self.func_ncalls.items():
            result[func] = list()
            for nth in range(1, ncalls + 1):
                entry_t, exit_t = self.func_call_time[(func, nth)]
                elapse_t = exit_t - entry_t
                result[func].append((nth, elapse_t))
        for k, v in result.items():
            print(f"{k}: {v}")

    def dump_raw(self):
        for func, ncalls in self.func_ncalls.items():
            print(f"{func}: {ncalls}")
            for nth in range(1, ncalls + 1):
                value = self.func_call_time[(func, nth)]
                print(f"{(func, nth)}: {value}")

    def dump_nan(self):
        for func, ncalls in self.func_ncalls.items():
            num_nan = 0
            for nth in range(1, ncalls + 1):
                entry_t, exit_t = self.func_call_time[(func, nth)]
                if exit_t is math.nan:
                    if num_nan == 0:
                        print(f"{func}: {ncalls}")
                    num_nan += 1
                    if num_nan <= 3:
                        # Only print the first 3 entries
                        print(f"{(func, nth)}: {(entry_t, exit_t)}")
                    else:
                        print("...")
                        break

    def dump_acc_time(self):
        result = dict()
        for func, ncalls in self.func_ncalls.items():
            result[func] = list()
            elapse_t = 0.0
            for nth in range(1, ncalls + 1):
                entry_t, exit_t = self.func_call_time[(func, nth)]
                elapse_t += exit_t - entry_t
            result[func].append(elapse_t)
        for k, v in result.items():
            if v[0] < pow(10, -2):
                print(f"time({k}) = {v[0] * 1000} ms")
            else:
                print(f"time({k}) = {v[0]} s")

    def dump_n_reset(self):
        self.dump()
        self.reset()

    def entry(self, name):
        try:
            e = self.func_ncalls[name]
        except KeyError:
            self.func_ncalls[name] = 1
            self.func_call_time[(name, 1)] = (time.time(), math.nan)
        else:
            self.func_ncalls[name] += 1
            e += 1
            self.func_call_time[(name, e)] = (time.time(), math.nan)

    def exit(self, name):
        try:
            e = self.func_ncalls[name]
        except KeyError:
            raise RuntimeError(f"No entry for function {name}.")
        else:
            entry_t, exit_t = self.func_call_time[(name, e)]
            assert (exit_t != math.nan)
            self.func_call_time[(name, e)] = (entry_t, time.time())


"""
Unit test

s = SnapShot()
s.entry("fa")
time.sleep(2.451)
s.exit("fa")
s.entry("fb")
time.sleep(1.153)
s.exit("fb")
s.entry("fa")
time.sleep(1.003)
s.exit("fa")
s.entry("fc")
time.sleep(1.045)
s.entry("fb")
time.sleep(0.012)
s.exit("fb")
s.exit("fc")

s.entry("fb")
s.entry("fb")
s.entry("fb")
s.entry("fb")
s.entry("fb")
s.entry("fa")

s.dump_raw()
s.dump()
s.dump_acc_time()
s.dump_nan()
"""