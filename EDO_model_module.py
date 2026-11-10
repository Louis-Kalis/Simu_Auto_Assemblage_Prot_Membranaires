import numpy as np
from scipy import odeint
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
                 diffusion_mode : str,
                 diffusion_cst : None|float,
                 monomer_radius : float,
                 gamma : float,
                 j_off : float,
                 phi : float,
                 mu : float|None,
                 temperature : float|None):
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
        self.temperature = temperature
    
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
                -self.gamma*(sqrt(m) + sqrt(m) - sqrt(n+m))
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