import yfinance as yf
import pandas as pd
import numpy as np
import math
from datetime import date, timedelta
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from sampler import Sampler


def SSxy_calculation(return_array_1, return_array_2, last_idx, mean1=None, mean2=None):
#return array 1 is predictor and return array 2 is response variable
    SSxy = 0
    if mean1 is None:
        mean_1 = return_array_1.mean()
    else:
        mean_1 = mean1
    if mean2 is None:
        mean_2 = return_array_2.mean()
    else:
        mean_2 = mean2
    for return_idx in range(0, last_idx):
        SSxy += (return_array_1.iloc[return_idx] - mean_1) * (return_array_2.iloc[return_idx] - mean_2)
    return SSxy
def SSxx_calculation(return_array, mean_value, last_idx):
#Works as SSyy also
    SSxx = 0
    for return_idx in range(0, last_idx):
        SSxx += ((return_array.iloc[return_idx] - mean_value)**2)
    return SSxx