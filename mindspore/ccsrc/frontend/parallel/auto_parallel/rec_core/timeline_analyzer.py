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


def OpenModelStructureFile(modelStructureFilePath, modelName):
    """Return model structure objects from json file."""

    with open(modelStructureFilePath) as f:
        model_file = json.load(f)
    for modelData in model_file:
        if modelName in modelData["name"]:
            return modelData
    print("ERROR: Not found model in file of model structure")
    return False


#   Timeline parser


def GetStepInfo(timelineData):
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
            if cpt == 2:
                stepStart = obj["ts"]
            if cpt == 3:
                stepEnd = obj["ts"]
    stepTime = stepEnd - stepStart
    return (stepStart, stepEnd, stepTime)


def GetPredefinedCellFromDuration(stepStart, stepEnd, timelineData, modelData):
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
                elements.append(elem)
    return elements


def GetAutoPartitionCellFromDuration(stepStart, stepEnd, timelineData, modelData):
    """Get autoPartition cell objects from certain duration."""
    elements = []
    for elem in timelineData:
        if "dur" not in elem:
            continue
        if (
                elem["ts"] >= stepStart
                and elem["ts"] + elem["dur"] <= stepEnd
                and modelData["autoPartitionCell"] in elem["name"]
                and elem not in elements
        ):
            elements.append(elem)
    return elements


def OpenTimelineFilesFromFolder(modelData, timelineFolderPath):
    """Return timeline objects from json file."""
    predefinedCellData = []
    autoPartitionCellData = []
    for fileName in [
            file for file in os.listdir(timelineFolderPath) if file.endswith(".json")
    ]:
        with open(timelineFolderPath + fileName) as jsonFile:
            timelineData = json.load(jsonFile)
            stepStart, stepEnd, stepTime = GetStepInfo(timelineData)
            print("STEP INFO: step time = ", stepTime, " micro second.\n")
            predefinedCellData += GetPredefinedCellFromDuration(
                stepStart, stepEnd, timelineData, modelData
            )
            autoPartitionCellData += GetAutoPartitionCellFromDuration(
                stepStart, stepEnd, timelineData, modelData
            )
    data = predefinedCellData + autoPartitionCellData
    return data, predefinedCellData, autoPartitionCellData


#   Timeline mapper


def GetAutoPartitionCell(modelData, timelineData):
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


def MapExecutionTimeAndCell(
        modelData, autoPartitionCellList, predefinedCellData, autoPartitionCellData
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
            if autoPartitionCell in elem["name"]:
                cellDuration[autoPartitionCell] += elem["dur"] / 1000
    return cellDuration


def AverageCostOfAutoPartitionCells(autoPartitionCellList, cellDuration):
    """Calculate the average cost for autoPartition cells."""
    total_cost = 0
    for autoPartitionCell in autoPartitionCellList:
        total_cost += cellDuration[autoPartitionCell]
    return total_cost / len(autoPartitionCellList)


#   transform execution time into cost for each cell


def CostTransformer(cellDuration, averageCost, modelData):
    """Data structure transoformation."""
    profilingCost = {}
    for cell in cellDuration:
        for predefinedCell in modelData["predefinedCell"]:
            if predefinedCell in cell:
                profilingCost[cell] = cellDuration[cell]
    autoPartitionName = modelData["autoPartitionCell"]
    profilingCost[autoPartitionName] = averageCost
    return profilingCost


#   write cost into output .json file


def CostFileWriter(modelData, profilingCost):
    """Write cost into json file."""
    outputData = {
        "PredefinedCells": modelData["predefinedCell"],
        "CellsWithProfilingCost": profilingCost,
    }
    print("output data : ", outputData)
    with open("pipeline_config.json", "w") as outfile:
        json.dump(outputData, outfile)


if __name__ == "__main__":
    model = sys.argv[1]
    modelFile = sys.argv[2]
    timelineFolder = sys.argv[3]

    modelInfo = OpenModelStructureFile(modelFile, model)
    (
        predefinedCellDataSet,
        autoPartitionCellDataSet,
    ) = OpenTimelineFilesFromFolder(modelInfo, timelineFolder)
    autoPartitionCells = GetAutoPartitionCell(modelInfo, autoPartitionCellDataSet)
    cellDurationMap = MapExecutionTimeAndCell(
        modelInfo, autoPartitionCells, predefinedCellDataSet, autoPartitionCellDataSet
    )
    autopartitionCellCost = AverageCostOfAutoPartitionCells(autoPartitionCells, cellDurationMap)
    cost = CostTransformer(cellDurationMap, autopartitionCellCost, modelInfo)
    CostFileWriter(modelInfo, cost)
