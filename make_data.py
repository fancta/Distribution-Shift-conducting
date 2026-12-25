# 在空目录中用相同种子还原基础数组，不覆盖已有数据。
import numpy as np
import pandas as pd
import scipy, sklearn, matplotlib
import matplotlib.pyplot as plt
from scipy.special import expit, logit
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.datasets import load_digits,load_breast_cancer
from threadpoolctl import threadpool_limits
from pathlib import Path
from IPython.display import display, Markdown
import sys, json
limit=threadpool_limits(limits=1)

def avg(x,w):
    return np.sum(x*w)/np.sum(w)
def ess(w):
    return float(np.sum(w)**2/np.sum(w**2))
def rbfs(X,h):
    return np.exp(-cdist(X,X,'sqeuclidean')/(2*h*h))
def lr(X,y,**kw):
    return LogisticRegression(max_iter=1500,**kw).fit(X,y)

def make(seed):
    r=np.random.default_rng(seed)
    x=r.normal(size=(800,32))
    t=r.normal(size=x.shape)
    return dict(source=x,target=t,noise=r.random(800),coin=r.random(800))
if __name__=='__main__':
    path=Path('data.npz')
    if path.exists():
        raise FileExistsError('请到空目录运行，已有 data.npz。')
    np.savez_compressed(path,**{f's{s}_{k}':a for s in [17,29,43,71,101] for k,a in make(s).items()})
