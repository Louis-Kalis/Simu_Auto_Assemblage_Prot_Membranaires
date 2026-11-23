import numpy as np
import pandas as pd

from scipy.integrate import solve_ivp
from tqdm import tqdm, trange
from math import sqrt, exp, log, pi
from numpy import float32

k_b = 1.380649*10**(-23)
gamma_euler = 0.5772156649

class EDOSimulator:
    """class for solution calculation according to 
    'Nonequilibrium Raftlike Membrane Domains under Continuous
    Recycling' and its equations.
    """
    def __init__(self,
                 init_Cn_vector : np.ndarray,
                 monomer_radius : float,
                 gamma : float,
                 j_off : float,
                 j_on : float,
                 diffusion_cst = 10**(-4)):
        self.Cn_vector = init_Cn_vector #state of the
        #different normalized concentration for each polymer
        #sizes.
        self.Cn_vector_size = len(self.Cn_vector) #Useful
        #for non-redondancy.
        self.diffusion_cst = diffusion_cst #the diffusion
        #constant (if it is a constant, None if not)
        self.monomer_radius = monomer_radius #(in meters)
        self.gamma = gamma #relative chemical cinetic size
        #effect
        self.j_off = j_off #conglomerate withdrowal rate
        self.j_on = j_on #conglomerate adding rate
        #tqdm progress bar variables
        #cinetic_constant to initialize
        self.k_fus, self.k_sciss_mat = self.calc_cinetic_cst()
    
    def calc_cinetic_cst(self):
        """Calculate the value of the cinetic constants for 
        fusion and scission given the aggregates' sizes.

        Args: None

        Returns:
            float: the fusion cinetic constant that will be
            used for calculation (or error message if the
            mode is not correct).
        """
        fus_cste = self.diffusion_cst/(pi*(self.monomer_radius**2))
        sciss_cste_matrix = np.zeros(
            shape=(self.Cn_vector_size, self.Cn_vector_size),
            dtype=float32
        )
        print("initializing cinetic constants ...")
        for i in trange(self.Cn_vector_size) :
            for j in range(self.Cn_vector_size) :
                sciss_cste_matrix[i,j] = exp(
                            -self.gamma*(sqrt(i+1) + sqrt(j+1) - sqrt(i+j+2))
                            )
        final_sciss_cste_matrix = np.zeros(
            shape=(self.Cn_vector_size, self.Cn_vector_size),
            dtype=float32
        )
        for k in range(self.Cn_vector_size-1):
            final_sciss_cste_matrix[k, k+1:] = sciss_cste_matrix[k, :self.Cn_vector_size-k-1]
        print("finished initialization")
        return fus_cste, final_sciss_cste_matrix
    
    def calc_external_flux_term(self, n:int):
        """Calculate the term for the membrane renewal
        participation in the polymer flux.

        Args:
            n (int): size of the polymer.

        Returns:
            float: Value of the external flux participation
            for the given polymer size.
        """
        if n == 1 :
            sigma = self.j_on - self.j_off*self.Cn_vector[0]
        else :
            sigma = -self.j_off*self.Cn_vector[n-1]
        return sigma
    
    def dCn_dt(self):
        """Computes the whole speed vector for all considered n.

        Returns:
            np.ndarray: vector containing the speed for all con-
            sidered n.
        """
        #fusion creation increments for all Cn
        fus_creation = np.zeros(self.Cn_vector_size, dtype=float32)
        fus_creation[1:] = 0.5*self.k_fus*np.convolve(
            self.Cn_vector, self.Cn_vector
        )[:self.Cn_vector_size-1]
        #scission creation increments for all Cn
        sciss_creation = self.k_sciss_mat@self.Cn_vector
        #fusion destruction terms for all Cn
        part = np.zeros(self.Cn_vector_size, dtype=float32)
        part[:self.Cn_vector_size-1] = np.cumsum(self.Cn_vector)[:self.Cn_vector_size-1][::-1]
        fus_dest = self.k_fus*self.Cn_vector*part
        #scission destruction terms for all Cn
        sciss_dest = 0.5*self.k_sciss_mat.sum(axis=0)*self.Cn_vector
        #sigma vector
        sigma = -self.j_off*self.Cn_vector
        sigma[0] = self.j_on - self.j_off*self.Cn_vector[0]
        ###
        d_Cn_dt = sigma + fus_creation + sciss_creation - fus_dest - sciss_dest
        return d_Cn_dt
    
    def d_Cn_dt_with_active_update(
        self,
        t:float,
        last_Cn:np.ndarray
    ):
        """Calculate the speed at wich a given concentration
        varies.

        Args:
            last_Cn (np.ndarray): last updated version of the
            Cn vector, that needs to actively replace the last
            value during the finite element computation so that
            the right hand side value of the vector is always
            correct.
            t (float): time at wich to calculate the speed (not
            necessary in the speed calculation but necessary for
            FE library).

        Returns:
            np.ndarray: vector containing the speed for all con-
            sidered n.
        """
        self.Cn_vector = last_Cn
        return self.dCn_dt()
    
    def launch_computations(
        self,
        starting_time=0.0,
        end_time=10**9
    ):
        """_summary_

        Args:
            starting_time (int, optional): starting time of
            the simulation (in seconds).
            Defaults to 0.
            end_time (int, optional): ending time of the
            simulation (in seconds).
            Defaults to 500.
            time_step (float, optional): temporal length of
            the time step used for the simulation (in seconds).
            Defaults to 5.

        Returns:
            pd.DataFrame: the temporal serie of the Cn_vector
            values during the simulation time span.
        """
        #computation
        print("starting F.E. computation ...")
        solution = solve_ivp(
            fun = self.d_Cn_dt_with_active_update,
            y0 = self.Cn_vector,
            t_span = (starting_time, end_time),
            method = "LSODA",
            rtol=1e-8,
            atol=1e-20)
        t_sol, Cn_time_serie, verdict, success = solution.t, solution.y, solution.message, solution.success
        if success :
            print("F.E. computation finished !")
            print(f"verdict : {verdict}", "\n")
        else :
            print("WARNING : F.E. computation failed ...")
            print(f"verdict : {verdict}", "\n")
        print("starting data arrangement...")
        step_nb = t_sol.shape
        L_polymer_size = []
        L_time_dim = np.array([], dtype=float32)
        L_Cn_dim = np.array([], dtype=float32)
        for i in trange(len(self.Cn_vector)):
            L_polymer_size += [i+1 for k in range(step_nb[0])]
            L_time_dim = np.concat((L_time_dim, t_sol))
            L_Cn_dim = np.concat((L_Cn_dim, Cn_time_serie[i]))
        d = {"polymer_size":L_polymer_size,
             "time":L_time_dim,
             "normalized_concentration":L_Cn_dim}
        df = pd.DataFrame(d)
        print("done !")
        return df