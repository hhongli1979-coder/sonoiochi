#!/bin/bash

# Example:sh run_benchmark_nets.sh -r /home/temp_test -m /home/temp_test/models -e import_ms_and_mslite
while getopts "r:m:e:l:" opt; do
    case ${opt} in
        r)
            release_path=${OPTARG}
            echo "release_path is ${OPTARG}"
            ;;
        m)
            models_path=${OPTARG}
            echo "models_path is ${OPTARG}"
            ;;
        e)
            backend=${OPTARG}
            echo "backend is ${OPTARG}"
            ;;
        l)
            level=${OPTARG}
            echo "level is ${OPTARG}"
            ;;
        ?)
        echo "unknown para"
        exit 1;;
    esac
done

ms_whl_path=${release_path}/mindspore-*.whl
mslite_whl_path=${release_path}/mindspore_lite-*.whl
basepath=$(pwd)

pip uninstall mindspore -y
pip uninstall mindspore-lite -y

pip install ${ms_whl_path}
pip install ${mslite_whl_path}

cp ${models_path}/mobilenetv2.mindir ${basepath}

pytest -vra ${basepath}/python/import_ms_and_mslite/test_api_import_ms_and_mslite.py
pytest -vra ${basepath}/python/import_ms_and_mslite/test_api_import_mslite_and_ms.py
pytest -vra ${basepath}/python/import_ms_and_mslite/test_only_import_ms_and_mslite.py
pytest -vra ${basepath}/python/import_ms_and_mslite/test_only_import_mslite_and_ms.py

rm -rf ${basepath}/mobilenetv2.mindir