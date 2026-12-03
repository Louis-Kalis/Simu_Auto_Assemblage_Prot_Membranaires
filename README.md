This repository is part of a programation project for the master SBCP (Paris-Saclay ; Sorbonne ; Paris-Cité).

The project revolves around the work of Matthew S. Turner et al. in "Nonequilibrium Raftlike Membrane Domains under Continuous Recycling" and it subject : the dynamic of protein aggregation on cell's surface.

With our work, we try to reproduce the paper's approach by implementing an EDO simulator for the master equation given in the paper (implemented in EDO_model_module.py, and used in notebook_EDO.ipynb). We also try to implement a simple Gillespie algorithm to recreate the described dynamics in a probabilistic manner, to see weither or not the results converges (implementation : Gillespie_model_module.py ; use : Notebook_Gillespie.ipynb).
Lastly, we have made a module that let us format all results from all simulations, in order to easily plot all data in a similar manner, making it easier to compare (implementation : plot_module.py ; use : notebook_plot.ipynb).