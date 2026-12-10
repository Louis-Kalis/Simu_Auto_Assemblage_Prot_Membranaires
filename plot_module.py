import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from joblib import Parallel, delayed
from tqdm import tqdm, trange
from math import sqrt, exp, log, pi

from numpy import float32

jet = plt.get_cmap("jet")

class DataCalc:
    """object dealing with the kind of data we generate
    with the other modules. It converts a kind of data
    into the others in order to plot all of them similarly,
    making each approach comparable.
    """
    def __init__(self,
                 normalized_concentration_time_series = None,
                 absolute_population_time_series = None,
                 nb_iteration = 1
                 ):
        """init.

        Args:
            normalized_concentration_time_series (pd.DataFrame, optional): 
            Dataframe containing the time serie of normalized concentrations
            as simulated by EDO_model_module. Defaults to None.
            absolute_population_time_series (pd.DataFrame, optional): 
            Dataframe containinf the time serie of aggregate's absolute counts
            as simulated by Gillespie_model_module. Defaults to None.
        """
        self.norm_con_serie = normalized_concentration_time_series
        self.abs_pop_serie = absolute_population_time_series
        self.mean_size_serie = None
        self.complete_info(nb_iteration)
    
    def complete_info(self, nb_iteration:int):
        """Checks the state of the available informations given by the user in order
        to calculate the other data format needed for comparison.
        """
        print("Checking available informations and data to compute from it...")
        if (self.norm_con_serie is not None and self.abs_pop_serie is None) :
            print("absolute population series does not need to be calculated")
            if self.mean_size_serie is None :
                print("calculating mean size of all aggregates...")
                self.calc_n_bar_from_serie(nb_iteration)
                print("done !")
        elif (self.norm_con_serie is None and self.abs_pop_serie is not None) :
            print("Normalized concentration series is will be calculated from time series of absolute population of aggregates")
            print("calculating normalized concentration series...")
            self.calc_norm_con(nb_iteration)
            print("done !")
            if self.mean_size_serie is None :
                print("calculating mean size of all aggregates...")
                self.calc_n_bar_from_serie(nb_iteration)
                print("done !")
        elif (self.norm_con_serie is not None and self.abs_pop_serie is not None) :
            print("All complete data is given.")
            if self.mean_size_serie is None :
                print("calculating mean size of all aggregates...")
                self.calc_n_bar_from_serie(nb_iteration)
                print("done !")
        else :
            print("Error : Not enough data is given...")
            print("please check that you at gave time series for absolute count of aggregate sizes or time series of normalized concentrations.")
        
    def calc_norm_con(self, nb_iteration:int):
        """If the normalized concentrations are not available, takes the absoulte counts and computes
        the corresponding normalized concentration time serie.
        """
        df = self.abs_pop_serie
        #the function handles the data differently if we inform
        #it that we give it iterated experiments
        if nb_iteration >= 2 :
            curr_df = df[:(len(df)//nb_iteration)]
            total_per_time = curr_df.groupby("time")["count"].transform("sum")
            d = {
                "time": curr_df["time"],
                "aggregate_size": curr_df["aggregate_size"],
                "normalized_concentration": curr_df["count"] / total_per_time,
                }
            df_con = pd.DataFrame(d)
            for i in range(1,nb_iteration):
                curr_df = df[i*(len(df)//nb_iteration):(i+1)*(len(df)//nb_iteration)]
                total_per_time = curr_df.groupby("time")["count"].transform("sum")
                d = {
                "time": curr_df["time"],
                "aggregate_size": curr_df["aggregate_size"],
                "normalized_concentration": curr_df["count"] / total_per_time,
                }
                df_con = pd.concat([df_con, pd.DataFrame(d)], axis = 0)
            self.norm_con_serie = df_con
        #default handling (no iterations)
        else :
            total_per_time = df.groupby("time")["count"].transform("sum")

            self.norm_con_serie = pd.DataFrame({
                "time": df["time"],
                "aggregate_size": df["aggregate_size"],
                "normalized_concentration": df["count"] / total_per_time,
            })
        
    def calc_n_bar_from_single_moment(self, df_t:pd.DataFrame):
        """at a single instant t, calculate the mean size of all existing aggregates.
        Args:
            df_t (pd.DataFrame): data at t.

        Returns:
            float: mean aggregate size.
        """
        N = len(df_t["time"])
        Cn_sum = sum(df_t["normalized_concentration"])
        L_n_Cn = np.array(
            [df_t["normalized_concentration"].iloc[i]*df_t["aggregate_size"].iloc[i] for i in range(N)]
        )
        n_Cn_sum = sum(L_n_Cn)
        n_bar = n_Cn_sum/Cn_sum
        return n_bar

    def calc_n_bar_from_serie(self, nb_iteration:int):
        """Calculate the mean size of all aggregates at each instants of
        all the time serie.
        """
        df = self.norm_con_serie
        #the function handles the data differently if we inform
        #it that we give it iterated experiments
        if nb_iteration >= 2 :
            time_dim = np.sort(pd.unique(df["time"]))
            time = []
            n_bar_dim = []
            for i in trange(len(time_dim)):
                t = time_dim[i]
                df_t = df.loc[df.loc[:,"time"] == t]
                for j in range(nb_iteration):
                    df_t_prime = df_t[j*(len(df_t)//nb_iteration):(j+1)*(len(df_t)//nb_iteration)]
                    n_bar_dim.append(
                        self.calc_n_bar_from_single_moment(
                            df_t = df_t_prime
                        )
                    )
                    time.append(t)
            d = {"time":time,
                "n_bar":n_bar_dim}
        #default handling (no iterations)
        else :
            time_dim = np.sort(pd.unique(df["time"]))
            n_bar_dim = []
            for i in trange(len(time_dim)):
                t = time_dim[i]
                n_bar_dim.append(
                    self.calc_n_bar_from_single_moment(
                        df_t = df.loc[df.loc[:,"time"] == t]
                    )
                )
            d = {"time":time_dim,
                "n_bar":n_bar_dim}
        self.mean_size_serie = pd.DataFrame(d)
    
    def plot_n_bar(self):
        """plot the mean size of all aggregates along time."""
        sns.lineplot(
            data=self.mean_size_serie,
            x = "time",
            y= "n_bar"
        )
    
    def plot_normalized_concentration(self):
        """plot normalized concentration of all sizes of aggregates along time.
        """
        sns.lineplot(
            data=self.norm_con_serie,
            x="time",
            y="normalized_concentration",
            hue="aggregate_size",
            palette="tab20",
            legend=False
        )
    
    def plot_aggregate_count(self):
        """plot the count of each aggregate size along time.
        """
        if self.abs_pop_serie is None :
            print("No absolute population data is available.")
        else :
            sns.lineplot(
                data=self.abs_pop_serie,
                x="time",
                y="count",
                hue="aggregate_size",
                palette="tab20",
                legend=False
            )
        
    def plot_N_histogram(self):
        """plot the histogram of the aggregate sizes colored by
        instants."""
        if self.abs_pop_serie is None :
            print("No absolute population data is available.")
        else:
            sns.histplot(
                data= self.abs_pop_serie,
                x="aggregate_size",
                hue="time",
                palette=jet,
                legend=False
            )