"""
ATIO -- All Trains in One
"""
from .singleTask import *

__all__ = ['ATIO']

class ATIO():
    def __init__(self):
        self.TRAIN_MAP = {
            # single-task
            'tfn': TFN,
            'dlf': DLF,
            'base':BaseModel,
        }
    
    def getTrain(self, args):
        return self.TRAIN_MAP[args['model_name']](args)
