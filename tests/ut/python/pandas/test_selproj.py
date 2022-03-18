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

N_ROWS = 1000000
N_COLS = 128
N_PARTITIONS = 1


def test_selection_projection(args):
    def create_large_df(module, lazy_mode):
        l_rows = rows
        l_columns = columns
        if l_rows < 0:
            l_rows = N_ROWS
        if l_columns < 0:
            l_columns = N_COLS
        # the number of repetitions of each value in the dataset
        if l_rows < 10000:
            repeats = 1
        else:
            repeats = 10

        start = 1000000  # the starting value of the generated number
        step = 1  # the increment of each generated number
        unique_values = math.ceil(l_rows / repeats)  # work on the rounding
        rows_after_rounding = unique_values * repeats

        # Generate a [rows x 1] array of numbers from <start> to <end> repeating <n> times
        array = np.arange(start, start + unique_values, step).repeat(repeats).reshape(rows_after_rounding, 1)
        np.random.shuffle(array)
        data = array.copy()
        for i in range(1, l_columns):
            temp_array = array.copy()
            # When the dataframe is large (100M), this shuffle below takes a significant portion of the entire run time.
            # np.random.shuffle(temp_array)
            data = np.concatenate((data, temp_array), axis=1)
        col_names = ['col'+str(i) for i in range(1, l_columns+1)]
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
        return df

    def generate_test(num_output_columns, selectivity: float):
        # Generate the output columns by randomly picking them
        output_columns = []
        for i in range(1, num_output_columns+1):
            suffix = np.random.randint(1, columns)
            while 'col' + str(suffix) in output_columns:
                suffix = np.random.randint(1, columns)
            output_columns.append('col' + str(suffix))

        # Pick another column to use in the predicate
        suffix = np.random.randint(1, columns)
        pred_col = 'col' + str(suffix)
        # Include the predicate column to check the result.
        # Even it is already in the output, we still add it
        # so that we have a consistent shape of the result across all the configurations.
        # Note: Each configuration picks a random set of output columns and the column used in the predicate.
        output_columns.append(pred_col)
        comp_op = '<='
        alt_comp_op = 'le'

        l_rows = rows

        repeats = 10  # the number of repetitions of the same number in the dataset
        start = 1000000  # the starting value of the generated number
        unique_values = math.ceil(l_rows / repeats)  # work on the rounding
        if selectivity <= pow(10, -6):
            # select 1/(10^-6) from the input df
            l_selectivity = pow(10, -6)
        elif selectivity <= pow(10, -5):
            l_selectivity = pow(10, -5)
        elif selectivity <= pow(10, -4):
            l_selectivity = pow(10, -4)
        elif selectivity <= pow(10, -3):
            l_selectivity = pow(10, -3)
        elif selectivity <= pow(10, -2):
            l_selectivity = pow(10, -2)
        elif selectivity <= pow(10, -1):
            l_selectivity = pow(10, -1)
        else:
            l_selectivity = pow(10, 0)
        constant = start + int(unique_values * l_selectivity)

        stmt: str = "df[df.{0} {1} {2}][{3}]".format(pred_col, comp_op, constant, output_columns)
        return stmt

    def test_pandas(df, num_output_columns, selectivity):
        command = generate_test(num_output_columns, selectivity)
        df = eval(command)
        return command, df

    def test_mindspore(df, num_output_columns, selectivity):
        # It generates the same statement as in pandas mode.
        command = generate_test(num_output_columns, selectivity)
        df = eval(command)
        return command, df

    def test_mindspore_lazy_mode(df, num_output_columns, selectivity):
        command = generate_test(num_output_columns, selectivity)
        ms_pd.config.mode = 'lazy'
        try:
            plan = eval(command)
            # df = ms_pd.debug(plan, pr_stats=False, pr_details=False, pr_runtime=True)
            df = ms_pd.run(plan)
        finally:
            ms_pd.config.mode = 'eager'

        return command, df

    def run_test(test_modules, create_fn):
        print("create function is", create_fn.__name__)

        prev_module = ""
        prev_lazy = False
        prev_parallelism = ""
        prev_part_size = (0, 0)
        prev_df = None
        if rows <= pow(10, 3):
            exponent_list = [-3, -2, -1]
        elif rows <= pow(10, 4):
            exponent_list = [-4, -3, -2]
        elif rows <= pow(10, 5):
            exponent_list = [-5, -4, -3]
        elif rows <= pow(10, 6):
            exponent_list = [-6, -5, -4, -3]
        else:
            exponent_list = [-7, -6, -5, -4]

        baseline_result = dict()
        for _test_suite, _module, _lazy_mode, _parallelism, _part_size in test_modules:
            if _module == "ms_pd":
                print("setting mindspore config, old val", module.config.concurrency, "new val", _parallelism)
                _module.config.concurrency = _parallelism
                _module.config.partition_shape = _part_size
            for i in range(1, repeat + 1):
                for num_output_columns in [2, 16]:
                    assert num_output_columns < columns
                    for exponent in exponent_list:
                        selectivity = pow(10, exponent)
                        if prev_module == _module and prev_lazy == _lazy_mode and \
                                prev_parallelism == _parallelism and prev_part_size == _part_size:
                            skip_create_fn = True
                            df = prev_df
                        else:
                            skip_create_fn = False
                            prev_module = _module
                            prev_lazy = _lazy_mode
                            prev_parallelism = _parallelism
                            prev_part_size = _part_size
                        print("### rows={0}, columns={1}, out_columns={2}, selectivity= 10^{3}, run={4}".format(
                            rows, columns, num_output_columns, exponent, i))
                        t1 = time.time()
                        if not skip_create_fn:
                            # Try to influence Python to free up the memory
                            # when df holds up the big df from previous run
                            df = None
                            df = create_fn(_module, _lazy_mode)
                            prev_df = df
                        t2 = time.time()
                        # Run profiler to capture the run-time stats
                        if profiling:
                            pr = cProfile.Profile()
                            pr.enable()
                        run_command, run_result = _test_suite(df, num_output_columns, selectivity)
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
                            baseline_result[(num_output_columns, exponent)] = run_result.shape
                        else:
                            try:
                                orig_result = baseline_result[(num_output_columns, exponent)]
                            except KeyError:
                                print("No baseline result to compare.")
                            else:
                                # Check the answer
                                assert orig_result == run_result.shape

    print("Run the selection/projection performance test")

    rows = args.rows
    columns = args.columns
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
        if args.partitions > 0 and args.partitions <= 1024:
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
    run_test(modules, create_large_df)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    # default is pandas, valid options are {"pd", "ms"}
    parser.add_argument("--mode", default="pd", type=str, help="valid values: pd or ms")
    # default is run_test1, 0 is ms_pd baseline, 2 is run_test2
    parser.add_argument("--rows", default=N_ROWS, type=int, help=f"default: {N_ROWS}")
    parser.add_argument("--columns", default=N_COLS, type=int, help=f"default: {N_COLS}")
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
        test_selection_projection(args)
        t_end = time.time()
        print(f"End time = {time.asctime()}")
        print(f"Total execution time = {t_end - t_start} seconds")
