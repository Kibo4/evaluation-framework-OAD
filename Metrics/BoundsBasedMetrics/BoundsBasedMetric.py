from abc import abstractmethod
from typing import List

from Classes.Label import Label
from Classes.Sequence import Sequence
import numpy as np


class BoundsBasedMetric:
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def Evaluate(self, sequence: List[Sequence], prediction: List[List[Label]], pathExport: str):
        pass

    @abstractmethod
    def EvaluateSequence(self, sequence: Sequence, prediction: List[Label]):
        pass

    @abstractmethod
    def AggregateMultiFold(self, resultsFolds: List, pathResult: str):
        pass

    def GetPrecisionRecallF1(self, TP_per_class, FP_per_class, Count_per_class):
        Precision_c = np.divide(TP_per_class, TP_per_class + FP_per_class, out=np.array([None] * len(TP_per_class)),
                                where=TP_per_class + FP_per_class != 0)
        Recall_c = np.divide(TP_per_class, Count_per_class, out=np.array([None] * len(TP_per_class)),
                             where=Count_per_class != 0)
        F1_c = np.array([None] * len(TP_per_class))
        for i in range(len(Precision_c)):
            if Precision_c[i] == 0.0 or Recall_c[i] == 0.0:
                F1_c[i] = 0.0
            elif Precision_c[i] is not None and Recall_c[i] is not None:
                F1_c[i] = 2.0 * Precision_c[i] * Recall_c[i] / (Precision_c[i] + Recall_c[i])
            else:
                F1_c[i] = None

        TPAll = np.sum(TP_per_class)
        FPAll = np.sum(FP_per_class)
        CountAll = np.sum(Count_per_class)
        Precision = TPAll / (TPAll + FPAll) if TPAll + FPAll != 0 else None
        Recall = TPAll / CountAll if CountAll != 0 else None
        F1 = 2 * Precision * Recall / (Precision + Recall) if Precision is not None and Recall is not None else None
        return Precision_c, Recall_c, F1_c, Precision, Recall, F1, TPAll, FPAll, CountAll

    def GetDescriptiveString(self, nbClass, TP_per_class, FP_per_class, Count_per_class, Precision_c, Recall_c, F1_c,
                             Precision, Recall, F1, TPAll, FPAll, CountAll, total_NTtoD_per_class=None):
        space = 6
        resultSTR = "Per class score : \n"
        resultSTR += "class              : " + " ; ".join([str(i) + " "*(space-len(str(i)) )for i in range(nbClass+1)]) + "\n"
        if TP_per_class is not None:
            resultSTR += "TP per class       : " + " ; ".join([str(v) + " "*(space-len(str(v)) )for v in TP_per_class]) + "\n"
            resultSTR += "FP per class       : " + " ; ".join([str(v) + " "*(space-len(str(v)) )for v in FP_per_class]) + "\n"
            resultSTR += "Count per class    : " + " ; ".join([str(c) + " "*(space-len(str(c)) )for c in Count_per_class]) + "\n"
        resultSTR += "Precision per class: " + " ; ".join(
            [("%.3f" % v )+ " "*(space-len("%.3f" % v)) if v is not None else "None"+" "*(space-4) for v in Precision_c]) + "\n"
        resultSTR += "Recall    per class: " + " ; ".join(
            [("%.3f" % v) + " "*(space-len("%.3f" % v)) if v is not None else "None"+" "*(space-4) for v in Recall_c]) + "\n"
        resultSTR += "FScore    per class: " + " ; ".join(
            [("%.3f" % v) + " "*(space-len("%.3f" % v)) if v is not None else "None"+" "*(space-4) for v in F1_c]) + "\n"
        if total_NTtoD_per_class is not None:
            resultSTR += "NTtoD     per class: " + " ; ".join(
                [("%.3f" % v) + " " * (space - len("%.3f" % v)) if v is not None else "None"+" "*(space-1) for v in total_NTtoD_per_class]) + "\n"
        resultSTR += "\n"
        resultSTR += "Overall score: \n"
        if TPAll is not None:
            resultSTR += "TP:        " + str(TPAll) + "\n"
            resultSTR += "FP:        " + str(FPAll) + "\n"
            resultSTR += "Count:     " + str(CountAll) + "\n"
        resultSTR += "Precision: " + ("%.3f" % Precision if Precision is not None else "None") + "\n"
        resultSTR += "Recall:    " + ("%.3f" % Recall if Recall is not None else "None") + "\n"
        resultSTR += "FScore:    " + ("%.3f" % F1 if F1 is not None else "None") + "\n"
        if total_NTtoD_per_class is not None:
            total = 0
            countToDiv = 0
            for idc,v in enumerate(total_NTtoD_per_class):
                if TP_per_class[idc] is None or v is None:
                    continue
                countToDiv += TP_per_class[idc]
                total += v * TP_per_class[idc]
            total = total / countToDiv if countToDiv != 0 else None
            resultSTR += "NTtoD:     " + ("%.3f" % total if total is not None else "None" )+ "\n"
        return resultSTR
