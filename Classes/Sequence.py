from typing import List

import numpy as np

from Classes.Label import Label


class Sequence:
    def __init__(self, sequenceName, labels:List[Label]):
        self.name = sequenceName
        self.labels = labels
        self.lastFrame =   max(map(lambda x:x.endFrame,labels))

    def getPerFrameLabel(self):
        perFrameLabel = np.zeros([self.lastFrame+1])
        for label in self.labels:
            perFrameLabel[label.startFrame:label.endFrame+1] = label.classID
        return perFrameLabel

    def __str__(self):
        return self.name + " " + str(self.labels)

