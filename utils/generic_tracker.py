import pyOSC3 as OSC
import cv2
import time
import mediapipe as mp
import numpy as np
import threading

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions


# what is specific to each detector ?
# - the detector : 
# - landmark connections for drawing
# - drawing_style

# work in progress : tracker modularization 
class TrackerBase():
    def __init__(self, **kwargs):
        defaults = {
            'detector': lambda,
            'draw_function': lambda 
        }
        args = defaults | kwargs
        for key, value in args.items():
            setattr(self, key, value)
