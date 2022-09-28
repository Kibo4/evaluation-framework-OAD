from typing import List


class Label:
    def __init__(self,classID,startFrame,endFrame,actionPoint=None):
        self.classID = classID
        self.startFrame = startFrame
        self.endFrame = endFrame
        self.actionPoint = actionPoint

    @classmethod
    def LabelsFromFile(cls, pathFile)->List["Label"]:
        labels = []
        with open(pathFile, 'r') as f:
            for line in f:
                line = line.strip()
                if line == '':
                    continue
                line = line.split(',')
                classID = int(line[0])
                startFrame = int(line[1])
                endFrame = int(line[2])
                if len(line) >= 4:
                    actionPoint = int(line[3])
                else:
                    actionPoint = None
                labels.append(Label(classID,startFrame,endFrame,actionPoint))
        return labels

    def __str__(self):
        return str(self.classID) + " " + str(self.startFrame) + " " + str(self.endFrame) + " " + str(self.actionPoint)