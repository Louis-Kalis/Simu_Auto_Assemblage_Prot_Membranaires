import numpy as np
from scipy import odeint

class EDOSimulator:
    """class for solution calculation according to 
    'Nonequilibrium Raftlike Membrane Domains under Continuous
    Recycling' and its equations.
    """
    def __init__(self,
                 diffusion_mode : str,
                 diffusion_cst : None|float,
                 monomer_radius : float,
                 monomer_height : float|None,
                 gamma : float,
                 j_off : float,
                 phi : float,
                 mu : float|None,
                 temperature : float|None):
        self.diffusion_mode = diffusion_mode #wether the
        #diffusion constant is the same whatever the size
        #of the conglomerate, or if it's a function of its
        #size.
        self.diffusion_cst = diffusion_cst #the diffusion
        #constant (if it is a constant, None if not)
        self.monomer_radius = monomer_radius #(in meters)
        self.monomer_height = monomer_height #(in meters
        #None if constant diffusion)
        self.gamma = gamma #relative chemical cinetic size
        #effect
        self.j_off = j_off #conglomerate withdrowal rate
        self.phi = phi #ratio between the rate of monomer
        #being added and the withdrawal (phi = j_on/j_off)
        self.mu = mu #dynamic viscosity of the outter liquid
        #(in kg by meter by second)
        self.temperature = temperature
        