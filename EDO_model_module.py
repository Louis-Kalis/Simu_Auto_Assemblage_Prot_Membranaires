import numpy as np
import pandas as pd

from scipy.integrate import odeint
from joblib import Parallel, delayed
from tqdm import tqdm, trange
from math import sqrt, exp, pi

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
                 phi : float,
                 diffusion_mode = "universal_cst",
                 diffusion_cst = -1.0,
                 mu = -1.0,
                 temperature = -1.0):
        self.Cn_vector = init_Cn_vector #state of the
        #different normalized concentration for each polymer
        #sizes.
        self.diffusion_mode = diffusion_mode #wether the
        #diffusion constant is the same whatever the size
        #of the conglomerate, or if it's a function of its
        #size.
        self.diffusion_cst = diffusion_cst #the diffusion
        #constant (if it is a constant, None if not)
        self.monomer_radius = monomer_radius #(in meters)
        self.gamma = gamma #relative chemical cinetic size
        #effect
        self.j_off = j_off #conglomerate withdrowal rate
        self.phi = phi #ratio between the rate of monomer
        #being added and the withdrawal (phi = j_on/j_off)
        self.mu = mu #dynamic viscosity of the outter liquid
        #(in kg by meter by second)
        self.temperature = temperature #in Kelvin
        #tqdm progress bar variables
        self.pbar = None #variable that will become the tqdm
        #object
        self.furthest_t = 0 #the variable that will be updated
        #to track the odeint computation progress
        self.t_end = None #the variable it will be compared to to
        #know where's the computation at
    
    def __getstate__(self):
        """the getstate function is here only to let tqdm
        pickle the EDOSimulator object correctly for the
        calculation progress monitoring.

        Returns:
            dict: a tqdm-ready copy of self.__dict__
        """
        state = self.__dict__.copy()
        state["pbar"] = None
        return state
    
    def calc_polymer_radius(self, monomers_nb:int):
        """Calculate the radius of any polymer using the monomer
        radius and the number of monomer it is composed of.
        We make the asumption that all polymer's geometry is a
        circle for which the total area is equal to the sum of
        the areas of the monomers it is composed of.
        With those assulptions, it is easy to proove by iteration
        that if the radius of the monomer is r_1, a polymer comp-
        osed of n monomers has a radius of sqrt(n)*r_1.

        Args:
            monomers_nb (int): the number of monomer that com-
            pose the polymer.
        Returns:
            float: radius of the polymer.
        """
        return sqrt(monomers_nb)*self.monomer_radius
    
    def calc_polymer_diffusion_cste(self, monomers_nb:int):
        """use the system's information to calculate the dif-
        fusion constant dor a polymer of size monomers_nb.

        Args:
            monomers_nb (int): the number of monomer that com-
            pose the polymer.
        Returns:
            float: value of the diffusion constant of the poly-
            mer.
        """
        boltzmann_energy = self.temperature*k_b
        r = self.calc_polymer_radius(monomers_nb=monomers_nb)
        mobility_factor = (1/(4*pi))*((1/(self.mu*r))-gamma_euler)
        return boltzmann_energy*mobility_factor
    
    def get_fusion_cinetic_cst(self, m:int, n:int):
        """Calculate the value of the cinetic constant for the
        fusion reaction depending on the diffusion mode given to
        the model.

        Args:
            m (int): first polymer size (if it is used
            by the model, None if not).
            n (int): second polymer size (if it is used
            by the model, None if not).

        Returns:
            float: the fusion cinetic constant that will be
            used for calculation (or error message if the
            mode is not correct).
        """
        if self.diffusion_mode == "universal_cst":
            D = self.diffusion_cst
            return D/(pi*(self.monomer_radius**2))
        elif self.diffusion_mode == "size_dependant":
            #for simplicity we choose the polymer that has the
            #smallest size (which is the one that diffuses the
            # most) for the calculations.
            cinetically_significant_size = min(m,n)
            D = self.calc_polymer_diffusion_cste(
                monomers_nb=cinetically_significant_size
                )
            return D/(pi*(self.monomer_radius**2))
        else:
            print("error : diffusion mode unknown")
            return "error : diffusion mode unknown"
    
    def get_scission_cinetic_cst(self, m:int, n:int):
        """Calculate the value of the cinetic constant for the
        scission reaction depending on the diffusion mode given
        to the model.

        Args:
            m (int): first polymer size (if it is used
            by the model, None if not).
            n (int): second polymer size (if it is used
            by the model, None if not).

        Returns:
            float: the scission cinetic constant that will be
            used for calculation (or error message if the mode
            is not correct).
        """
        if self.diffusion_mode == "universal_cst" or self.diffusion_mode == "size_dependant":
            k_fus = self.get_fusion_cinetic_cst(m=m, n=n)
            cinetic_diff_factor = exp(
                -self.gamma*(sqrt(m) + sqrt(n) - sqrt(n+m))
                )
            return k_fus*cinetic_diff_factor
        else :
            print("error : diffusion mode unknown")
            return "error : diffusion mode unknown"
    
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
            sigma = self.j_off*self.phi
        else :
            sigma = -self.j_off*self.Cn_vector[n-1]
        return sigma
    
    def calc_speed(self, n:int):
        """Given of given size of polymer, compute the
        speed at wich the normalized concentration of
        this polymer is varying.

        Args:
            n (int): size of the polymer considered.

        Returns:
            float: speed of variation (or str: error mes-
            sage if the diffusion mode is not known).
        """
        #term accounting for the external flux
        sigma = self.calc_external_flux_term(n=n)
        creation_from_smaller_units = 0.0
        creation_from_bigger_units = 0.0
        #if the diffusion constant is a constant of the
        #size of each polymer, we first load the fusion
        #cinetic constant in order to save calculation cost
        if self.diffusion_mode == "universal_cst" :
            k_fus = self.get_fusion_cinetic_cst(m=-1, n=-1)
            #term accounting for the creation from smaller
            # smaller units
            for i in range(1,n):
                k_scis1 = self.get_scission_cinetic_cst(
                    m = i,
                    n = n-i)
                fus_term1 = k_fus*self.Cn_vector[n-i-1]*self.Cn_vector[i-1]
                scis_term1 = k_scis1*self.Cn_vector[n-1]
                creation_from_smaller_units += (fus_term1 - scis_term1)
            creation_from_smaller_units *= 0.5
            #term accounting for the creation from the sci-
            #ssion from bigger units
            N = len(self.Cn_vector)
            for j in range(1, N+1):
                if (n+j)<=N :
                    k_scis2 = self.get_scission_cinetic_cst(
                        m = n,
                        n = j
                    )
                    scis_term2 = k_scis2*self.Cn_vector[n+j-1]
                    fus_term2 = k_fus*self.Cn_vector[n-1]*self.Cn_vector[j-1]
                    creation_from_bigger_units += (scis_term2 - fus_term2)
            return sigma + creation_from_bigger_units + creation_from_smaller_units
        #if the diffusion constant is a function of the size of
        # the polymer, all cinetic constant needs to be calculated
        # at each iteration.
        elif self.diffusion_mode == "size_dependant" :
            #term accounting for the creation from smaller
            # smaller units
            for i in range(n-1):
                k_fus1 = self.get_fusion_cinetic_cst(
                    m = i+1,
                    n = n-(i+1)
                )
                k_scis1 = self.get_scission_cinetic_cst(
                    m = i+1,
                    n = n)
                fus_term1 = k_fus1*self.Cn_vector[n-i-1]*self.Cn_vector[i]
                scis_term1 = k_scis1*self.Cn_vector[n-1]
                creation_from_smaller_units += (fus_term1 - scis_term1)
            creation_from_smaller_units *= 0.5
            #term accounting for the creation from the sci-
            #ssion from bigger units
            N = len(self.Cn_vector)
            for j in range(1,N+1):
                if (n+j)<=N :
                    k_fus2 = self.get_fusion_cinetic_cst(
                        m = n,
                        n = j
                    )
                    k_scis2 = self.get_scission_cinetic_cst(
                        m = n,
                        n = j
                    )
                    scis_term2 = k_scis2*self.Cn_vector[n+j-1]
                    fus_term2 = k_fus2*self.Cn_vector[n-1]*self.Cn_vector[j-1]
                    creation_from_bigger_units += (scis_term2 - fus_term2)
            return sigma + creation_from_bigger_units + creation_from_smaller_units
        else :
            print("error : diffusion mode unknown")
            return "error : diffusion mode unknown"
    
    def dCn_dt(self):
        """Computes the whole speed vector for all considered n.

        Returns:
            np.ndarray: vector containing the speed for all con-
            sidered n.
        """
        N = len(self.Cn_vector)
        d_Cn_dt = np.array([self.calc_speed(
                n = i+1
            ) for i in range(N)
        ])
        return d_Cn_dt
    
    def d_Cn_dt_with_active_update(
        self,
        last_Cn:np.ndarray,
        t:float
    ):
        """Calculate the speed at wich a given concentration
        varies.

        Args:
            last_Cn (np.ndarray): last updated version of the
            Cn vector, that needs to actively replace the last
            value during the finite element computation so that
            the right hand side value of the vector is always
            correct.
            t (float): time stamp at wich the system currently
            is (it is not used by the function but needs to be
            there for odeint computation and it tracking).

        Returns:
            np.ndarray: vector containing the speed for all con-
            sidered n.
        """
        self.Cn_vector = last_Cn
        if self.pbar is not None and t > self.furthest_t :
            curr_t = min(t, self.t_end)
            self.pbar.update(curr_t-self.furthest_t)
            self.furthest_t = curr_t
        return self.dCn_dt()
    
    def launch_computations(
        self,
        starting_time=0,
        end_time=500,
        step_nb = 100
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
        print("starting odeint computation ...")
        time_segment_length = end_time-starting_time
        t = np.linspace(starting_time, end_time, step_nb)
        #tqdm progress bar settup
        self.t_end = end_time
        self.furthest_t = starting_time
        with tqdm(
            total=time_segment_length,
        ) as self.pbar :
            Cn_time_serie = odeint(
                func = self.d_Cn_dt_with_active_update,
                y0 = self.Cn_vector,
                t = t
            )
        self.pbar = None
        print("odeint computations finished !", "\n")
        print("starting data arrangement...")
        L_polymer_size = []
        L_time_dim = np.array([])
        L_Cn_dim = np.array([])
        for i in trange(len(self.Cn_vector)):
            L_polymer_size += [i+1 for k in range(step_nb)]
            L_time_dim = np.concat((L_time_dim, t))
            L_Cn_dim = np.concat((L_Cn_dim, Cn_time_serie[:,i]))
        d = {"polymer_size":L_polymer_size,
             "time":L_time_dim,
             "normalized_concentration":L_Cn_dim}
        df = pd.DataFrame(d)
        print("finished !")
        return df