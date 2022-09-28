import os
from typing import List, Tuple

import numpy as np

from Classes.Label import Label
from Classes.Sequence import Sequence
from Graphics.ExportVisualResult import drawSequence
from Metrics.BoundsBasedMetrics.ActionBasedScore import ActionBasedScore

from Metrics.BoundsBasedMetrics.BoundedOnlineDetectionOverlap import BoundedOnlineDetectionOverlap
from Metrics.BoundsBasedMetrics.BoundsBasedMetric import BoundsBasedMetric
from Metrics.BoundsBasedMetrics.BoundedOfflineOverlap import BoundedOfflineOverlap
from Metrics.BoundsBasedMetrics.DetectionToActionPoint import DetectionToActionPoint
from Metrics.FrameBasedMetrics.DetectionToActionPoint_simplified import DetectionToActionPoint_simplified
from Metrics.FrameBasedMetrics.FrameBasedMetric import FrameBasedMetric
from Metrics.FrameBasedMetrics.PerFrame_All import PerFrame_All
from Metrics.FrameBasedMetrics.SmoothRatioPrediction_Liu import SmoothRatioObservation_Liu

alphas_BoundedOverlap = [0.0, 0.2, 0.4, 0.6]
tolerance_T = 4 # 4 frames, for Action based F1 (Bloom G3D)
exportPerSequenceDetailResult = False
canCorrect = False


def defineMetricsBounded(nbClass):
    metricsBounded = []
    metricsBounded += [BoundedOfflineOverlap(a, nbClass, exportPerSequenceDetailResult) for a in
                       alphas_BoundedOverlap]
    metricsBounded += [BoundedOnlineDetectionOverlap(a, nbClass, canCorrect, exportPerSequenceDetailResult) for a in
                       alphas_BoundedOverlap]
    metricsBounded += [ActionBasedScore(tolerance_T, nbClass, exportPerSequenceDetailResult)]
    metricsBounded += [DetectionToActionPoint(nbClass, exportPerSequenceDetailResult)]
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

    metricsBounded = defineMetricsBounded(nbClass)
    metricsFramebased = defineMetricsPerFrame(nbClass)

    filesBounds = os.listdir(pathBoundsPrediction)
    if pathFramesPrediction is not None :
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
        ExportVisual(pathBoundsPrediction, pathFramesPrediction, pathLabel,pathOutputResult,nbClass)

    if doBoundsEval:
        EvaluateBoundedPrediction(pathLabel, pathBoundsPrediction, metricsBounded, pathOutputResult)
    if doPerFrameEval:
        EvaluatePerFramePrediction(pathLabel, pathFramesPrediction,metricsFramebased,pathOutputResult)

def ExportVisual(pathBoundsPrediction,pathFramesPrediction, pathLabel, pathOutputResult,nbClass):
    filesBoundsPred = os.listdir(pathBoundsPrediction)
    labelsPredPerFrame = None
    for file in filesBoundsPred:
        labelsGT = Label.LabelsFromFile(pathLabel + file)
        labelsPred = Label.LabelsFromFile(pathBoundsPrediction + file)
        if pathFramesPrediction is not None:
            labelsPredPerFrame = ReadPerFramePrediction(pathFramesPrediction + file)
        drawSequence(pathOutputResult +"Visual/", file, labelsGT, labelsPred,labelsPredPerFrame, nbClass)


def EvaluateBoundedPrediction(pathLabels: str, pathBoundsPrediction: str, metricsBounded: List[BoundsBasedMetric],
                              pathOutputResultGeneral: str):
    pathOutputResultGeneral = pathOutputResultGeneral + "BoundsBasedEval/"
    files = os.listdir(pathBoundsPrediction)
    multiFold = False
    foldsPredFolders = [pathBoundsPrediction]
    pathOutputResults = [pathOutputResultGeneral]
    if os.path.isdir(files[0]):
        print("Folders founds in pathBoundsPrediction, consider Mutli-Fold evaluation")
        multiFold = True
        foldsPredFolders = [pathBoundsPrediction + f + "/" for f in files]
        pathOutputResults = [pathOutputResultGeneral + f + "/" for f in files]

    fold: List[Tuple[List[Sequence], List[List[Label]]]] = []
    for ifoldFolder in range(len(foldsPredFolders)):
        filesFold = os.listdir(foldsPredFolders[ifoldFolder])
        if os.path.isdir(foldsPredFolders[ifoldFolder] + filesFold[0]):
            raise Exception("Sub Folders founds in pathBoundsPrediction, No sub-fold allowed")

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

    metricB: BoundsBasedMetric
    for metricB in metricsBounded:
        outputResultMetric = []
        for i,(sequences, predictions) in enumerate(fold):
            result = metricB.Evaluate(sequences, predictions, pathOutputResults[i])
            outputResultMetric.append(result)
        if multiFold:
            metricB.AggregateMultiFold(outputResultMetric, pathOutputResultGeneral)


def ReadPerFramePrediction(file)->List[int]:
    f = open(file, "r")
    line = f.readlines()[0]
    f.close()
    return list(map(int,line.split(" ")))

def EvaluatePerFramePrediction(pathLabels, pathFramesPrediction,metricsFramebased,pathOutputResultGeneral):
    pathOutputResultGeneral = pathOutputResultGeneral + "FrameBasedEval/"
    files = os.listdir(pathFramesPrediction)
    multiFold = False
    foldsPredFolders = [pathFramesPrediction]
    pathOutputResults = [pathOutputResultGeneral]
    if os.path.isdir(files[0]):
        print("Folders founds in pathBoundsPrediction, consider Mutli-Fold evaluation")
        multiFold = True
        foldsPredFolders = [pathFramesPrediction + f + "/" for f in files]
        pathOutputResults = [pathOutputResultGeneral + f + "/" for f in files]

    fold: List[Tuple[List[Sequence], List[List[int]]]] = []
    for ifoldFolder in range(len(foldsPredFolders)):
        filesFold = os.listdir(foldsPredFolders[ifoldFolder])
        if os.path.isdir(foldsPredFolders[ifoldFolder] + filesFold[0]):
            raise Exception("Sub Folders founds in pathBoundsPrediction, No sub-fold allowed")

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

    metricB: FrameBasedMetric
    for metricB in metricsFramebased:
        outputResultMetric = []
        for i, (sequences, predictions) in enumerate(fold):
            result = metricB.Evaluate(sequences, predictions, pathOutputResults[i])
            outputResultMetric.append(result)
        if multiFold:
            metricB.AggregateMultiFold(outputResultMetric, pathOutputResultGeneral)

# pathProtocole = "C:\workspace2\Datasets\OAD\log\protocole.txt"
pathProtocole = "C:\workspace2\Datasets\Chalearn\protocoleOLT.txt"

EvaluationGivenOneProtocoleFile(pathProtocole)