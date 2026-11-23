import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from tqdm import tqdm, trange
from math import sqrt, exp, log, pi

from numpy import float32

class DataCalc:
    """_summary_
    """
    def __init__(self,
                 normalized_concentration_time_series = None|pd.DataFrame,
                 absolute_population_time_series = None|pd.DataFrame
                 ):
        self.norm_con_serie = normalized_concentration_time_series
        self.abs_pop_serie = absolute_population_time_series
        self.mean_size_serie = None
        self.complete_info()
    
    def complete_info(self):
        print("Checking available informations and data to compute from it...")
        if self.norm_con_serie is not None and self.abs_pop_serie is None :
            print("absolute population series is will be calculated from time series of normalized concentration of aggregates")
            print("calculating absolute population series...")
            self.calc_abs_pop()
            print("done !")
            if self.mean_size_serie is None :
                print("calculating mean size of all aggregates...")
                self.calc_n_bar_from_serie()
                print("done !")
        elif self.norm_con_serie is None and self.abs_pop_serie is not None :
            print("Normalized concentration series is will be calculated from time series of absolute population of aggregates")
            print("calculating normalized concentration series...")
            self.calc_norm_con()
            print("done !")
            if self.mean_size_serie is None :
                print("calculating mean size of all aggregates...")
                self.calc_n_bar_from_serie()
                print("done !")
        elif self.norm_con_serie is not None and self.abs_pop_serie is not None :
            print("All complete data is given.")
            if self.mean_size_serie is None :
                print("calculating mean size of all aggregates...")
                self.calc_n_bar_from_serie()
                print("done !")
        else :
            print("Error : Not enough data is given...")
            print("please check that you at gave time series for absolute count of aggregate sizes or time series of normalized concentrations.")
    
    def calc_abs_pop(self):
        WIP = 0
        
    def calc_norm_con(self):
        df = self.abs_pop_serie
        time_dim = np.sort(pd.unique(df["time"]))
        N = len(time_dim)
        L_tot_pop = np.array(
            [sum(df.loc[df.loc[:, "time"] == time_dim[i]].loc[:, df.columns != 'time']) for i in range(N)]
        )
        L_norm_con = np.array(
            [df.loc[df.loc[:, "time"] == time_dim[i]]/L_tot_pop[i] for i in range(N)]
        )
        d = {"time" : [],
             ""}
        
    def calc_n_bar_from_single_moment(self, df_t):
        N = len(df_t["time"])
        Cn_sum = sum(df_t["normalized_concentration"])
        L_n_Cn = np.array(
            [df_t["normalized_concentration"].iloc[i]*df_t["aggregate_size"].iloc[i] for i in range(N)]
        )
        n_Cn_sum = sum(L_n_Cn)
        n_bar = n_Cn_sum/Cn_sum
        return n_bar

    def calc_n_bar_from_serie(self):
        df = self.norm_con_serie
        time_dim = np.sort(pd.unique(df["time"]))
        n_bar_dim = Parallel(n_jobs=-1)(
            delayed(self.calc_n_bar_from_single_moment)(
                df_t = df.loc[df.loc[:,"time"] == t]
            )
            for t in time_dim
        )
        d = {"time":time_dim,
            "n_bar":n_bar_dim}
        self.mean_size_serie = pd.DataFrame(d)
        