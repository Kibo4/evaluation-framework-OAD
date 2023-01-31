import os
from typing import List, Tuple, Any, Dict, Type

import numpy as np

import Metrics
from Metrics.BoundsBasedMetrics.LatencyAwareScore import LatencyAwareScore
from Metrics.ExistingResult import ExistingResult, CURRENT_APPROACH_NAME

from Classes.Label import Label
from Classes.Sequence import Sequence
from Graphics.ExportVisualResult import drawSequence
from Metrics.BoundsBasedMetrics.ActionBasedScore import ActionBasedScore
from Metrics.BoundsBasedMetrics.BoundedOnlineDetection import BoundedOnlineDetectionOverlap
from Metrics.BoundsBasedMetrics.BoundsBasedMetric import BoundsBasedMetric
from Metrics.BoundsBasedMetrics.BoundedOfflineOverlap import BoundedOfflineOverlap
from Metrics.BoundsBasedMetrics.DetectionToActionPoint import DetectionToActionPoint
from Metrics.FrameBasedMetrics.DetectionToActionPoint_simplified import DetectionToActionPoint_simplified
from Metrics.FrameBasedMetrics.FrameBasedMetric import FrameBasedMetric
from Metrics.FrameBasedMetrics.PerFrame_All import PerFrame_All
from Metrics.FrameBasedMetrics.SmoothRatioPrediction_Liu import SmoothRatioObservation_Liu

alphas_BoundedOverlap = [0.0,0.2,0.4,0.6,0.8,0.95]
tolerance_T = 4  # 4 frames, for Action based F1 (Bloom G3D)

#Latency aware
delta_frames_latency = 10
useStartFrameInsteadOfNegativeDelta = True

exportPerSequenceDetailResult = False
canCorrect = False
summary = True
CURRENT_APPROACH_NAME.NAME = "OLT-C3D"
def defineMetricsBounded(nbClass):
    metricsBounded = []
    metricsBounded += [BoundedOfflineOverlap(a, nbClass, exportPerSequenceDetailResult) for a in
                       alphas_BoundedOverlap]
    metricsBounded += [BoundedOnlineDetectionOverlap(a, nbClass, canCorrect, exportPerSequenceDetailResult) for a in
                       alphas_BoundedOverlap]
    metricsBounded += [BoundedOnlineDetectionOverlap(a, nbClass, True, exportPerSequenceDetailResult) for a in
                       alphas_BoundedOverlap]
    metricsBounded += [ActionBasedScore(tolerance_T, nbClass, exportPerSequenceDetailResult)]
    metricsBounded += [DetectionToActionPoint(nbClass, exportPerSequenceDetailResult)]
    metricsBounded += [LatencyAwareScore(nbClass, exportPerSequenceDetailResult,delta_frames_latency, useStartFrameInsteadOfNegativeDelta)]
    return metricsBounded


def defineMetricsPerFrame(nbClass):
    metricsBounded = []
    metricsBounded += [PerFrame_All(nbClass, exportPerSequenceDetailResult)]
    metricsBounded += [DetectionToActionPoint_simplified(nbClass, exportPerSequenceDetailResult)]
    metricsBounded += [SmoothRatioObservation_Liu(nbClass, exportPerSequenceDetailResult)]
    return metricsBounded





def EvaluationGivenOneProtocoleFile(pathProtocoleFile):
    f = open(pathProtocoleFile, "r")
    lines = f.readlines()
    f.close()
    args = eval("".join(lines))
    # dbName = args["dbName"]
    pathLabel = args["pathLabel"]
    pathBoundsPrediction = args["pathBoundsPrediction"]
    pathFramesPrediction = args["pathFramesPrediction"]
    pathOutputResult = args["pathOutputResult"]
    nbClass = args["nbClass"]
    doExportVisual = args["doExportVisual"]
    pathExistingResults = args["pathExistingResults"]

    if pathExistingResults is not None:
        print("Existing results will be loaded from: ", pathExistingResults)
        try :
            with open(pathExistingResults, "r") as f:
                lines = f.readlines()
                try:
                    ExistingResult.existingResults = eval("\n".join(lines))
                    print("set existing results", ExistingResult.existingResults)
                except SyntaxError as e:
                    print(
                      "Syntaxe error while reading existing results file. Please check the file, should be python syntax.",
                      "File not used.",
                      e.msg)
                    ExistingResult.existingResults = None
        except FileNotFoundError as e:
            print("Existing results file not found. File not used.", e.strerror)
            ExistingResult.existingResults = None

    metricsBounded = defineMetricsBounded(nbClass)
    metricsFramebased = defineMetricsPerFrame(nbClass)

    filesBounds = os.listdir(pathBoundsPrediction)
    if pathFramesPrediction is not None:
        filesPerFrame = os.listdir(pathFramesPrediction)
    doBoundsEval = True
    doPerFrameEval = True
    if len(filesBounds) == 0:
        print("No files in the folder pathBoundsPrediction, will compute only per frame metrics")
        doBoundsEval = False

    if pathFramesPrediction is None or len(filesPerFrame) == 0:
        print("No files in the folder pathFramesPrediction, will compute only bounds metrics")
        doPerFrameEval = False

    if not doBoundsEval and not doPerFrameEval:
        raise Exception(
            "No files in the folder pathBoundsPrediction and pathFramesPrediction, cannot not compute any metrics")

    if doExportVisual:
        ExportVisual(pathBoundsPrediction, pathFramesPrediction, pathLabel, pathOutputResult, nbClass)

    if doBoundsEval:
        EvaluateBoundedPrediction(pathLabel, pathBoundsPrediction, metricsBounded, pathOutputResult)
    if doPerFrameEval:
        EvaluatePerFramePrediction(pathLabel, pathFramesPrediction, metricsFramebased, pathOutputResult)


def ExportVisual(pathBoundsPrediction, pathFramesPrediction, pathLabel, pathOutputResult, nbClass):
    labelsPredPerFrame = None
    filesInFold = os.listdir(pathBoundsPrediction)
    foldsPredFolders = [""]
    if os.path.isdir(pathBoundsPrediction+filesInFold[0]): # multi folds
        foldsPredFolders = [ f + "/" for f in filesInFold]
    for ifoldFolder in range(len(foldsPredFolders)):
        filesInFold = os.listdir(pathBoundsPrediction+foldsPredFolders[ifoldFolder])
        if os.path.isdir(pathBoundsPrediction+foldsPredFolders[ifoldFolder] + filesInFold[0]):
            raise Exception("Sub Folders founds in pathBoundsPrediction, No sub-fold allowed",pathBoundsPrediction+foldsPredFolders[ifoldFolder] + filesInFold[0], "is a directory")
        for file in filesInFold:
            labelsGT = Label.LabelsFromFile(pathLabel + file)
            labelsPred = Label.LabelsFromFile(pathBoundsPrediction+foldsPredFolders[ifoldFolder] + file)
            if pathFramesPrediction is not None:
                labelsPredPerFrame = ReadPerFramePrediction(pathFramesPrediction+foldsPredFolders[ifoldFolder] + file)
            drawSequence(pathOutputResult + "Visual/" +foldsPredFolders[ifoldFolder], file, labelsGT, labelsPred, labelsPredPerFrame, nbClass)


def EvaluateBoundedPrediction(pathLabels: str, pathBoundsPrediction: str, metricsBounded: List[BoundsBasedMetric],
                              pathOutputResultGeneral: str):
    print("Evaluation of Bounded Prediction")
    pathOutputResultGeneral = pathOutputResultGeneral + "BoundsBasedEval/"
    files = os.listdir(pathBoundsPrediction)
    multiFold = False
    foldsPredFolders = [pathBoundsPrediction]
    pathOutputResults = [pathOutputResultGeneral]
    if os.path.isdir(pathBoundsPrediction+files[0]):
        print("Folders founds in pathBoundsPrediction, consider Mutli-Fold evaluation")
        multiFold = True
        foldsPredFolders = [pathBoundsPrediction + f + "/" for f in files]
        pathOutputResults = [pathOutputResultGeneral + f + "/" for f in files]
        print("folds", foldsPredFolders)

    fold: List[Tuple[List[Sequence], List[List[Label]]]] = []
    for ifoldFolder in range(len(foldsPredFolders)):
        filesFold = os.listdir(foldsPredFolders[ifoldFolder])
        if os.path.isdir(foldsPredFolders[ifoldFolder] + filesFold[0]):
            raise Exception("Sub Folders founds in pathBoundsPrediction, No sub-fold allowed",foldsPredFolders[ifoldFolder] + filesFold[0], "is a directory")

        sequences: List[Sequence] = []
        preds: List[List[Label]] = []
        for file in filesFold:
            # print("Evaluating file: ", file)
            labelsGT = Label.LabelsFromFile(pathLabels + file)
            sequence = Sequence(file, labelsGT)
            labelsPred = Label.LabelsFromFile(foldsPredFolders[ifoldFolder] + file)
            sequences.append(sequence)
            preds.append(labelsPred)
        fold.append((sequences, preds))

    """
    Dict[type(Metric), List[Metric]]
    """
    metricPerType: List[Dict] = [{} for _ in range(len(fold))]
    metricB: BoundsBasedMetric
    for metricB in metricsBounded:
        outputResultMetric: List = []
        for iFold, (sequences, predictions) in enumerate(fold):
            if type(metricB) not in metricPerType[iFold]:
                metricPerType[iFold][type(metricB)] = []
            metricPerType[iFold][type(metricB)].append(metricB)
            result = metricB.Evaluate(sequences, predictions, pathOutputResults[iFold])
            outputResultMetric.append(result)
        if multiFold:
            metricB.AggregateMultiFold(outputResultMetric, pathOutputResultGeneral)

    if summary:
        for iFold in range(len(fold)):
            for metricType, metrics in metricPerType[iFold].items():
                metricType.Summary(metrics, pathOutputResults[iFold])






def ReadPerFramePrediction(file) -> List[int]:
    f = open(file, "r")
    line = f.readlines()[0]
    f.close()
    return list(map(int, line.split(" ")))


def EvaluatePerFramePrediction(pathLabels, pathFramesPrediction, metricsFramebased, pathOutputResultGeneral):
    print("Evaluation of frames Prediction")

    pathOutputResultGeneral = pathOutputResultGeneral + "FrameBasedEval/"
    files = os.listdir(pathFramesPrediction)
    multiFold = False
    foldsPredFolders = [pathFramesPrediction]
    pathOutputResults = [pathOutputResultGeneral]
    if os.path.isdir(pathFramesPrediction + files[0]):
        print("Folders founds in path frames, consider Mutli-Fold evaluation")
        multiFold = True
        foldsPredFolders = [pathFramesPrediction + f + "/" for f in files]
        pathOutputResults = [pathOutputResultGeneral + f + "/" for f in files]

    fold: List[Tuple[List[Sequence], List[List[int]]]] = []
    for ifoldFolder in range(len(foldsPredFolders)):
        filesFold = os.listdir(foldsPredFolders[ifoldFolder])
        if os.path.isdir(foldsPredFolders[ifoldFolder] + filesFold[0]):
            raise Exception("Sub Folders founds in path frames Prediction, No sub-fold allowed")

        sequences: List[Sequence] = []
        preds: List[List[int]] = []
        for file in filesFold:
            # print("Evaluating file: ", file)
            labelsGT = Label.LabelsFromFile(pathLabels + file)
            sequence = Sequence(file, labelsGT)
            if foldsPredFolders[ifoldFolder] is not None:
                perFramePred = ReadPerFramePrediction(foldsPredFolders[ifoldFolder] + file)
                preds.append(perFramePred)
            sequences.append(sequence)
        fold.append((sequences, preds))

    metricPerType: List[Dict] = [{} for _ in range(len(fold))]
    metricB: FrameBasedMetric
    for metricB in metricsFramebased:
        outputResultMetric: List = []
        for iFold, (sequences, predictions) in enumerate(fold):
            if type(metricB) not in metricPerType[iFold]:
                metricPerType[iFold][type(metricB)] = []
            metricPerType[iFold][type(metricB)].append(metricB)
            result = metricB.Evaluate(sequences, predictions, pathOutputResults[iFold])
            outputResultMetric.append(result)
        if multiFold:
            metricB.AggregateMultiFold(outputResultMetric, pathOutputResultGeneral)

    if summary:
        for iFold in range(len(fold)):
            for metricType, metrics in metricPerType[iFold].items():
                metricType.Summary(metrics, pathOutputResults[iFold])



# pathProtocole = "C:\workspace2\Datasets\OAD\log\protocole.txt"
# pathProtocole = "C:\workspace2\Datasets\OAD\log\protocoleVariants.txt"
# pathProtocole = "C:\workspace2\Datasets\G3D\protocole.txt"
# pathProtocole = "C:\workspace2\Datasets\MAD\protocole.txt"
# pathProtocole = "C:\workspace2\Datasets\G3D\protocoleOLT.txt"
# pathProtocole = "C:\workspace2\Datasets\MSRC12\protocoleOLT.txt"
# pathProtocole = "C:\workspace2\Datasets\MSRC12\protocoleJCRNN.txt"
# pathProtocole = "C:\workspace2\Datasets\OAD\log\protocoleOLT.txt"
# pathProtocole = "C:\workspace2\Datasets\OAD\log\protocoleSSNet.txt"
# pathProtocole = "C:\workspace2\Datasets\G3D\protocoleSSNet.txt"
# pathProtocole = "C:\workspace2\Datasets\MSRC12\protocoleSSNet.txt"
# pathProtocole = "C:\workspace2\Datasets\Chalearn\protocoleSSNet.txt"
pathProtocole = "C:\workspace2\Datasets\Chalearn\protocoleOLT.txt"
# pathProtocole = "C:\workspace2\Datasets\Chalearn\protocole.txt"
# pathProtocole = "C:\workspace2\Datasets\Chalearn\protocoleVariants.txt"

EvaluationGivenOneProtocoleFile(pathProtocole)
