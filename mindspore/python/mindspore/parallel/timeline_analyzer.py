# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Timeline analyzer for pipeline balancing."""
import sys
import json
import os


#   Model structure parser


def get_model_structure(modelStructure, modelName):
    for modelData in modelStructure:
        if modelName in modelData["name"]:
            return modelData
    print("ERROR: Not found model in file of model structure")
    return False


#   Timeline parser


def get_step_info(timelineData):
    """Return timeline objects during a training step."""
    opName = ""
    stepStart = 0
    stepEnd = 0
    cpt = 0
    for obj in timelineData:
        if "MatMul-op" in obj["name"]:
            opName = obj["name"]
    for obj in timelineData:
        if obj["name"] == opName:
            cpt += 1
            if cpt == 3:
                stepStart = obj["ts"]
            if cpt == 4:
                stepEnd = obj["ts"]
    stepTime = stepEnd - stepStart
    return (stepStart, stepEnd, stepTime)


def get_predefined_cell_from_duration(stepStart, stepEnd, timelineData, modelData):
    """Get predefined cell objects from certain duration."""
    elements = []
    for elem in timelineData:
        if "dur" not in elem:
            continue
        for predefinedCellName in modelData["predefinedCell"]:
            if (
                    elem["ts"] >= stepStart
                    and elem["ts"] + elem["dur"] <= stepEnd
                    and predefinedCellName in elem["name"]
                    and elem not in elements
            ):
                if "Model" in elem["name"]:
                    continue
                if not elem["name"].startswith("lm_head") and "Linear" in elem["name"]:
                    continue
                if "network-PanguAlphaHeadModel" in elem["name"]:
                    continue
                elements.append(elem)
    return elements


def get_autopartition_cell_from_duration(stepStart, stepEnd, timelineData, modelData):
    """Get autoPartition cell objects from certain duration."""
    elements = []
    for elem in timelineData:
        if "dur" not in elem:
            continue
        if (
                elem["ts"] >= stepStart
                and elem["ts"] + elem["dur"] <= stepEnd
                and modelData["autoPartitionCell"] in elem["name"] or "Receive-op" in elem["name"]
                and elem not in elements
        ):
            elements.append(elem)
    return elements


def open_timeline_files_from_folder(modelData, timelineFolderPath):
    """Return timeline objects from json file."""
    predefinedCellData = []
    autoPartitionCellData = []
    for fileName in [
            file for file in os.listdir(timelineFolderPath) if file.endswith(".json")
    ]:
        with open(timelineFolderPath + fileName) as jsonFile:
            timelineData = json.load(jsonFile)
            stepStart, stepEnd, stepTime = get_step_info(timelineData)
            print("STEP INFO: step time = ", stepTime, " micro second.\n")
            predefinedCellData += get_predefined_cell_from_duration(
                stepStart, stepEnd, timelineData, modelData
            )
            autoPartitionCellData += get_autopartition_cell_from_duration(
                stepStart, stepEnd, timelineData, modelData
            )
    return timelineData, predefinedCellData, autoPartitionCellData


#   Timeline mapper


def get_autopartition_cell(modelData, timelineData):
    """Get all the name of autoPartition cells."""
    autoPartitionCell = []
    for elem in timelineData:
        elemName = elem["name"]
        if (
                modelData["autoPartitionCell"] in elemName
                and elemName not in autoPartitionCell
        ):
            autoPartitionCell.append(elem["name"])
    return autoPartitionCell


def map_execution_time_and_cell(
        modelData, autoPartitionCellList, predefinedCellData, autoPartitionCellData, timelineData
):
    """Map each cell with its duration time."""
    cellDuration = {}
    for predefinedCell in modelData["predefinedCell"]:
        cellDuration[predefinedCell] = 0
    for autoPartitionCell in autoPartitionCellList:
        cellDuration[autoPartitionCell] = 0
    for elem in predefinedCellData:
        for predefinedCell in modelData["predefinedCell"]:
            if predefinedCell in elem["name"]:
                cellDuration[predefinedCell] += elem["dur"] / 1000
    for elem in autoPartitionCellData:
        for autoPartitionCell in autoPartitionCellList:
            if elem["name"].startswith(autoPartitionCell):
                if "Receive-op" in autoPartitionCellData[autoPartitionCellData.index(elem)+1]["name"] and elem["ts"]<autoPartitionCellData[autoPartitionCellData.index(elem)+1]["ts"] and elem["ts"]+ elem["dur"] > autoPartitionCellData[autoPartitionCellData.index(elem)+1]["ts"] + autoPartitionCellData[autoPartitionCellData.index(elem)+1]["dur"]:
                    cellDuration[autoPartitionCell] += elem["dur"] / 1000 - autoPartitionCellData[autoPartitionCellData.index(elem)+1]["dur"]/1000
                else:
                    cellDuration[autoPartitionCell] += elem["dur"] / 1000
    return cellDuration


def average_cost_of_autopartition_cells(autoPartitionCellList, cellDuration):
    """Calculate the average cost for autoPartition cells."""
    total_cost = 0
    for autoPartitionCell in autoPartitionCellList:
        total_cost += cellDuration[autoPartitionCell]
    return total_cost / len(autoPartitionCellList)


#   transform execution time into cost for each cell


def cost_transformer(cellDuration, averageCost, modelData):
    """Data structure transformation."""
    profilingCost = {}
    for cell in cellDuration:
        for predefinedCell in modelData["predefinedCell"]:
            if predefinedCell in cell:
                profilingCost[cell] = cellDuration[cell]
    autoPartitionName = modelData["autoPartitionCell"]
    profilingCost[autoPartitionName] = averageCost
    return profilingCost


#   write cost into output .json file


def cost_file_writer(modelData, profilingCost):
    """Write cost into json file."""
    outputData = {
        "PredefinedCells": modelData["predefinedCell"],
        "CellsWithProfilingCost": profilingCost,
    }
    print("output data : ", outputData)
    with open("pipeline_config.json", "w") as outfile:
        json.dump(outputData, outfile)


if __name__ == "__main__":
    modelStructure = [
    {
        "name": "Bloom_mindformers",
        "predefinedCell": {
            "LayerNorm": -1,
            "EmbeddingLayer": 0,
            "BloomHead": -1
        },
        "autoPartitionCell": "BloomBlock"
    },
    {
        "name": "Llama_mindformers",
        "predefinedCell": {
            "LlamaEmbedding": 0,
            "LlamaRMSNorm": -1,
            "Linear": -1
        },
        "autoPartitionCell": "DecodeLayer"
    },
    {
        "name": "Pangu_model_zoo",
        "predefinedCell": {
            "VocabEmbedding": -1,
            "EmbeddingLayer": 0,
            "QueryLayer": -1,
            "LayerNorm": -1,
            "PanGuHead": -1
        },
        "autoPartitionCell": "TransformerEncoderLayer"
    },
    {
        "name": "Pangu_mindformers",
        "predefinedCell": {
            "VocabEmbedding": -1,
            "EmbeddingLayer": 0,
            "QueryLayer": -1,
            "LayerNorm": -1,
            "PanguAlphaHead": -1
        },
        "autoPartitionCell": "TransformerEncoderLayer"
    }
]
    model = sys.argv[1]
    timelineFolder = sys.argv[2]

    modelInfo = get_model_structure(modelStructure, model)
    (   timeline_data,
        predefinedCellDataSet,
        autoPartitionCellDataSet,
    ) = open_timeline_files_from_folder(modelInfo, timelineFolder)
    autoPartitionCells = get_autopartition_cell(modelInfo, autoPartitionCellDataSet)
    cellDurationMap = map_execution_time_and_cell(
        modelInfo, autoPartitionCells, predefinedCellDataSet, autoPartitionCellDataSet, timeline_data
    )
    autopartitionCellCost = average_cost_of_autopartition_cells(autoPartitionCells, cellDurationMap)
    cost = cost_transformer(cellDurationMap, autopartitionCellCost, modelInfo)
    cost_file_writer(modelInfo, cost)
