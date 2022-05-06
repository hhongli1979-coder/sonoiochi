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
# ==============================================================================
import math
import numpy as np
import mindspore.pandas as ms_pd
import pandas as pd
import time

# For profiling
import cProfile
import pstats
import io
from pstats import SortKey

N_PARTITIONS = 1
N_ROWS = 1000000
# N_ROWS = 1000
N_COLS = 20
N_GROUPS = 1000
# N_GROUPS = 10
START_VALUE = 1  # the starting value of the generated number


def test_sel_over_gb(args):
    def create_test_data(module, lazy_mode):
        l_rows = rows
        l_columns = columns
        l_groups = groups

        start = math.log10(START_VALUE)
        unique_values = math.ceil(l_rows / l_groups)
        rows_after_rounding = unique_values * l_groups

        # Generate a [rows x 1] array of numbers from <start> to <end> repeating <n> times
        gbcol_value = np.arange(1, l_groups + 1, 1).repeat(rows_after_rounding / l_groups).reshape(
            rows_after_rounding, 1)
        payload = np.empty((0, 1))
        for i in range(l_groups):
            array = np.logspace(start, start + math.log10(i+2), num=unique_values, base=2.0, endpoint=False).reshape(
                unique_values, 1)
            payload = np.concatenate((payload, array), axis=0)
        data = np.concatenate((gbcol_value, payload), axis=1)
        np.random.shuffle(data)
        array = data[:, 1].reshape(rows_after_rounding, 1)
        for i in range(2, l_columns):
            temp_array = array.copy()
            # When the dataframe is large (100M), this shuffle below takes a significant portion of the entire run time.
            # np.random.shuffle(temp_array)
            data = np.concatenate((data, temp_array), axis=1)
        col_names = ['gbcol']
        for i in range(1, l_columns):
            col_names.append('col'+str(i))
        if lazy_mode:
            module.config.mode = 'lazy'
            try:
                plan = module.DataFrame(data, columns=col_names)
                df = module.run(plan)
            finally:
                module.config.mode = 'eager'
        else:
            df = module.DataFrame(data, columns=col_names)

        # print(f"df.shape = {df.shape}")
        # print(f"df = {df}")
        # print(f"df.groupby(by='gbcol').size() = {df.groupby(by='gbcol').size()}")
        return df, rows_after_rounding

    def generate_test(num_output_columns, selectivity: float):
        output_columns = ['gbcol']

        pred_col = 'gbcol'
        comp_op = '>'

        # Add more output columns from the dimension table by randomly picking them
        for i in range(1, num_output_columns+1):
            suffix = np.random.randint(1, columns)
            while 'col' + str(suffix) in output_columns:
                suffix = np.random.randint(1, columns)
            output_columns.append('col' + str(suffix))

        l_rows = rows
        l_groups = groups
        if selectivity <= 0.01:
            l_selectivity = 0.01
        elif selectivity <= 0.04:
            l_selectivity = 0.04
        elif selectivity <= 0.10:
            l_selectivity = 0.10
        elif selectivity <= 0.25:
            l_selectivity = 0.25
        elif selectivity <= 0.50:
            l_selectivity = 0.50
        else:
            l_selectivity = 1.00
        constant = math.floor((1 - l_selectivity) * l_groups)

        stmt1 = "df1.groupby(by='gbcol', as_index=False).sum()"
        stmt2 = "r1[r1.{0} {1} {2}][{3}]".format(pred_col, comp_op, constant, output_columns)
        return stmt1, stmt2

    def test_pandas(df1, df2, num_output_columns, selectivity):
        command1, command2 = generate_test(num_output_columns, selectivity)
        r1 = eval(command1)
        res = eval(command2)
        return command1 + "\n... " + command2, res

    def test_mindspore(df1, df2, num_output_columns, selectivity):
        # It generates the same statement as in pandas mode.
        command1, command2 = generate_test(num_output_columns, selectivity)
        r1 = eval(command1)
        res = eval(command2)
        return command1 + "\n... " + command2, res

    def test_mindspore_lazy_mode(df1, df2, num_output_columns, selectivity):
        command1, command2 = generate_test(num_output_columns, selectivity)
        ms_pd.config.mode = 'lazy'
        try:
            r1 = eval(command1)
            plan = eval(command2)
            # res = ms_pd.debug(plan, pr_stats=False, pr_details=True, pr_runtime=True)
            res = ms_pd.run(plan)
        finally:
            ms_pd.config.mode = 'eager'

        return command1 + "\n... " + command2, res

    def run_test(test_modules, create_fn):
        print("create function is", create_fn.__name__)

        prev_module = ""
        prev_lazy = False
        prev_parallelism = ""
        prev_part_size = (0, 0)
        prev_df1 = prev_df2 = None
        gb_ff_list = [0.01, 0.04, 0.10, 0.25, 0.50, 1.00]

        baseline_result = dict()
        for _test_suite, _module, _lazy_mode, _parallelism, _part_size in test_modules:
            if _module == ms_pd:
                print("setting mindspore config, old val", module.config.concurrency, "new val", _parallelism)
                _module.config.concurrency = _parallelism
                _module.config.partition_shape = _part_size
            for i in range(1, repeat + 1):
                for num_output_columns in [2, 16]:
                    assert num_output_columns < columns
                    for gb_ff in gb_ff_list:
                        if prev_module == _module and prev_lazy == _lazy_mode and \
                                prev_parallelism == _parallelism and prev_part_size == _part_size:
                            skip_create_fn = True
                            df1 = prev_df1
                            df2 = prev_df2
                        else:
                            skip_create_fn = False
                            prev_module = _module
                            prev_lazy = _lazy_mode
                            prev_parallelism = _parallelism
                            prev_part_size = _part_size
                        print("### rows={0}, columns={1}, out_columns={2}, ff(gb_column)= {3}, run={4}".format(
                            rows, columns, num_output_columns, gb_ff, i))
                        t1 = time.time()
                        if not skip_create_fn:
                            # Try to influence Python to free up the memory
                            # when df holds up the big df from previous run
                            df1 = df2 = None
                            df1, df2 = create_fn(_module, _lazy_mode)
                            prev_df1 = df1
                            prev_df2 = df2
                        t2 = time.time()
                        # Run profiler to capture the run-time stats
                        if profiling:
                            pr = cProfile.Profile()
                            pr.enable()
                        run_command, run_result = _test_suite(df1, df2, num_output_columns, gb_ff)
                        if profiling:
                            pr.disable()
                        t3 = time.time()
                        if skip_create_fn:
                            create_time = "<skip>"
                        else:
                            create_time = t2 - t1
                        function_time = t3 - t2
                        total_time = t3 - t1
                        print(f"### {_test_suite.__name__}:{_module.__name__}:lazy={_lazy_mode}, {_parallelism}, " +
                              f"partitions={_part_size[0]}x{_part_size[1]}, run_time={function_time}, " +
                              f"create_time={create_time},total={total_time}")
                        print(">>> {0}".format(run_command))
                        print(f"shape(result) = {run_result.shape}")

                        if show_result:
                            print(f"\nresult = \n{run_result.head}")

                        if profiling:
                            print("\nprofiling data")
                            # Output the run-time stats
                            s = io.StringIO()
                            sortby = SortKey.CUMULATIVE
                            ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
                            ps.print_stats()
                            print(s.getvalue())

                        # Check the result with the baseline
                        if _test_suite == test_pandas:
                            # We only compare the shape of the result
                            baseline_result[(num_output_columns, gb_ff)] = run_result.shape
                        else:
                            try:
                                orig_result = baseline_result[(num_output_columns, gb_ff)]
                            except KeyError:
                                print("No baseline result to compare.")
                            else:
                                # Check the answer
                                assert orig_result == run_result.shape

    print("Run the selection over groupby performance test")

    rows = args.rows
    columns = args.columns
    groups = args.groups
    if rows < 0:
        rows = N_ROWS
    # Round to the closest pow(10,n)
    elif rows < 1000:
        rows = 1000
    # Round to the closest of pow(10,n)
    else:
        for exp in range(4, 10):
            if rows < pow(10, exp):
                rows = round(rows / (pow(10, exp - 1)) * pow(10, exp - 1))
                break
    if rows > pow(10, 9):
        # Cap the maximum to 1 billion rows
        rows = pow(10, 9)

    # Cap the maximum to 128 columns
    if columns <= 0 or columns > N_COLS:
        columns = N_COLS

    if groups < 1000:
        groups = N_GROUPS
    else:
        for exp in range(4, 6):
            if groups < pow(10, exp):
                groups = round(groups / (pow(10, exp - 1)) * pow(10, exp - 1))
                break
    if groups > pow(10, 5):
        # Cap to 100,000 groups
        groups = pow(10, 5)
    if groups * 1000.0 > rows:
        # Always set each group to have at least approximately 1000 rows
        groups = math.ceil(rows / 1000)

    # Parse and interpret other input arguments
    if args.mode != 'pd':
        if args.mode != 'ms':
            print("Warning: change mode to 'mindspore.pandas'")
        module = ms_pd
        if args.parallelism == 'mt':
            parallelism = 'multithread'
        elif args.parallelism == 'mp':
            print("Warning: parallelism mp is not yet supported, change mode to 'mt'")
            parallelism = 'multithread'
        else:
            if args.parallelism != 'st':
                print("Warning: change parallelism to 'st'")
            parallelism = 'singlethread'
        if 0 < args.partitions <= 1024:
            if args.partitions < 16:
                partitions = (args.partitions, N_PARTITIONS)
            else:
                partitions = (args.partitions, 16)
        else:
            partitions = (N_PARTITIONS, N_PARTITIONS)
        if args.lazy_mode:
            lazy_mode = True
            test_suite = test_mindspore_lazy_mode
        else:
            lazy_mode = False
            test_suite = test_mindspore
    else:
        module = pd
        if args.parallelism != 'st':
            print("Warning: parallelism is ignore in mode 'pandas'")
        parallelism = 'singlethread'
        if args.partitions != 1:
            print("Warning: partitions is ignore in mode 'pandas'")
        partitions = (N_PARTITIONS, N_PARTITIONS)
        if args.lazy_mode:
            print("Warning: lazy_mode is ignore in mode 'pandas'")
        lazy_mode = False
        test_suite = test_pandas

    if args.compare_result:
        modules = [(test_pandas, pd, 'singlethread', '')]
    else:
        modules = []
    modules.append((test_suite, module, lazy_mode, parallelism, partitions))

    if args.repeat <= 1:
        repeat = 1
    elif args.repeat > 10:
        repeat = 10
    else:
        repeat = args.repeat
    profiling = args.profiling
    show_result = args.show_result
    run_test(modules, create_test_data)
    # create_test_data(module, lazy_mode)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    # default is pandas, valid options are {"pd", "ms"}
    parser.add_argument("--mode", default="pd", type=str, help="valid values: pd or ms")
    # default is run_test1, 0 is ms_pd baseline, 2 is run_test2
    parser.add_argument("--rows", default=N_ROWS, type=int, help=f"default: {N_ROWS}")
    parser.add_argument("--columns", default=N_COLS, type=int, help=f"default: {N_COLS}")
    parser.add_argument("--groups", default=N_GROUPS, type=int, help=f"default: {N_GROUPS}")
    # valid only when mode="ms"
    parser.add_argument("--partitions", default=N_PARTITIONS, type=int, help=f"default: {N_PARTITIONS}")
    # default is single-threading, valid options are {"st", "mt", "mp"}, "mt" and "mp" are valid only when mode="ms"
    parser.add_argument("--parallelism", default="st", type=str, help="valid values: st or mt")
    parser.add_argument("--repeat", default=1, type=int, help="run N times")
    parser.add_argument("--profiling", action='store_true', help="print cProfile output")
    parser.add_argument("--show_result", action='store_true', help="print (part of) the result")
    parser.add_argument("--compare_result", action='store_true', help="run the baseline and compare result")
    parser.add_argument("--lazy_mode", action='store_true', help="run the input plan in lazy mode")

    try:
        args = parser.parse_args()
    except argparse.ArgumentError:
        parser.print_help()
    else:
        print(f"Start time = {time.asctime()}")
        t_start = time.time()
        test_sel_over_gb(args)
        t_end = time.time()
        print(f"End time = {time.asctime()}")
        print(f"Total execution time = {t_end - t_start} seconds")
