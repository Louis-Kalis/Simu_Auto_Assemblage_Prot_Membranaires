import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
from matplotlib.colors import Normalize
from pathlib import Path

pas_glob = 1e-4

def evenements_possibles(X,k_prime,gamma,j_on,j_off):
    n_max=len(X)-1
    M_mtn=np.arange(len(X))@X
    evts={("apparition",1,0):j_on}
    if M_mtn==0:  
        # système vide : seule l'apparition est possible
        return evts                    

    presentes=np.flatnonzero(X).tolist()   # on vide notre tbl des zeros inutiles

    # fusions
    for a,i in enumerate(presentes):
        for j in presentes[a:]:
            if i+j>n_max:
                break
            if i==j:
                nb_paires=X[i]*(X[i]-1)/2
            else:
                nb_paires=X[i]*X[j] #i et j sont ordonnés
            if nb_paires>0:
                evts[("fusion",i,j)]=k_prime*nb_paires/M_mtn**2

	#fragmentations
    for n in presentes:
        if n>=2:
            for i in range(1,n//2+1):
                j=n-i
                k=k_prime*np.exp(-gamma*(np.sqrt(i)+np.sqrt(j)-np.sqrt(n)))
                evts[("fragmentation",i,j)]=k*X[n]/M_mtn
        # disparition d'un agrégat de taille n
        evts[("disparition",n,0)]=j_off*X[n]/M_mtn
    return evts

def tirage_temps_suivant(a_total,rng):
    return rng.exponential(1/a_total)

def pas_gillespie(X,k_prime,gamma,j_on,j_off,nb_aleatoire=None):
    rng=np.random.default_rng(nb_aleatoire)
    evenements=evenements_possibles(X,k_prime,gamma,j_on,j_off)
    cles=list(evenements)
    poids=np.array(list(evenements.values()),dtype=float)
    a_total=poids.sum()

    dt=tirage_temps_suivant(a_total,rng)
    indice=rng.choice(len(cles),p=poids/a_total)
    evenement=cles[indice]

    X_suivant=X.copy()
    action,i,j=evenement
    if action=="fusion":
        X_suivant[i]-=1
        X_suivant[j]-=1
        X_suivant[i+j]+=1
    elif action=="fragmentation":
        X_suivant[i+j]-=1
        X_suivant[i]+=1
        X_suivant[j]+=1
    elif action=="apparition":
        X_suivant[1]+=1
    else:                       # disparition
        X_suivant[i]-=1
    return dt,evenement,X_suivant

def simulation_gillespie(X_initial,k_prime,gamma,j_on,j_off,t_fin,nb_aleatoire=None):
    rng=np.random.default_rng(nb_aleatoire)
    X=X_initial.copy()
    t=0.0
    temps=[t]
    etats_systm=[X.copy()]

    while True:
        dt,evenement,X_suivant=pas_gillespie(X,k_prime,gamma,j_on,j_off,rng)
        if t+dt>=t_fin:                 
            temps.append(t_fin)
            etats_systm.append(X.copy())
            break
        t+=dt
        X=X_suivant
        if (X<0).any():                    
            raise ValueError("Effectif négatif")
        temps.append(t)
        etats_systm.append(X.copy())
    return np.asarray(temps),np.asarray(etats_systm)

def tracer_distributions(etats,temps,t_fin=1000,alpha=0.5, max_lignes=100):
    nb_lignes,nb_colonnes=etats.shape
    bords=np.arange(nb_colonnes)+0.5
    indices=np.linspace(0,nb_lignes-1,min(nb_lignes,max_lignes),dtype=int)

    fig,ax=plt.subplots(figsize=(10,5))
    cmap=plt.get_cmap("jet")
    norm=Normalize(vmin=0,vmax=t_fin)

    for i in indices:
        ax.stairs(etats[i, 1:],bords,fill=True,color=cmap(norm(temps[i])),alpha=alpha,linewidth=0,)

    couleurs=plt.cm.ScalarMappable(norm=norm,cmap=cmap)
    fig.colorbar(couleurs,ax=ax,label="Temps (s)")

    ax.set_xlabel("Taille de l’agrégat $n$")
    ax.set_ylabel("Nombre d’agrégats de taille $n$")
    return fig, ax

def exporter_distributions(etats,temps,t_fin=1000,dossier="histogrammes",alpha=0.5):
    dossier=Path(dossier)
    dossier.mkdir(parents=True,exist_ok=True)
    nb_lignes,nb_colonnes=etats.shape 
    bords=np.arange(nb_colonnes)+0.5
    ymax=max(1,etats.max()*1.05)

    cmap=plt.get_cmap("jet")
    norm=Normalize(vmin=0,vmax=t_fin)

    fig,ax=plt.subplots(figsize=(10, 5))
    try:
        hist=ax.stairs(etats[0,1:],bords,fill=True,alpha=alpha,linewidth=0) #initialise
        ax.set(xlim=(bords[0],bords[-1]),ylim=(0,ymax),xlabel="Taille de l’agrégat $n$",ylabel="Nombre d’agrégats de taille $n$",)
        couleurs=plt.cm.ScalarMappable(norm=norm,cmap=cmap)
        fig.colorbar(couleurs,ax=ax,label="Temps (s)")

        for i, (t, ligne) in enumerate(zip(temps,etats)):
            hist.set_data(values=ligne[1:])
            hist.set_facecolor(cmap(norm(t)))
            ax.set_title(f"Distribution des agrégats à t = {t:.3f} s")
            fig.savefig(dossier / f"hist_{i:06d}_t_{t:.3f}s.png", dpi=130)
    finally:
        plt.close(fig)

    return dossier

def tracer_concentrations_temps(etats,temps):
    tailles=np.arange(1,etats.shape[1])
    effectifs=etats[:, 1:]
    nb_monomeres=effectifs@tailles
    M=nb_monomeres[0]
    nb_agregats=effectifs.sum(axis=1)
    concentrations=effectifs/M
    taille_moyenne=np.divide(nb_monomeres,nb_agregats,out=np.full(len(temps),np.nan),where=nb_agregats>0)

    fig,(ax_c,ax_m)=plt.subplots(2,1,figsize=(10,7),sharex=True)

    for n,concentration in zip(tailles,concentrations.T):
        ax_c.step(temps,concentration,where="post",label=f"n={n}")

    ax_c.set_ylabel(r"$C_n(t)$")

    ax_m.step(temps, taille_moyenne, where="post")
    ax_m.set_xlabel("Temps (s)")
    ax_m.set_ylabel(r"Taille moyenne $\bar{n}$")
    return fig, (ax_c, ax_m)

def homogeneisation_av_n_mean(tps,taille_moyenne,pas):
    nv_temps=np.arange(tps[0],tps[-1],pas)
    n_mean_gillespies=np.zeros_like(nv_temps)
    for i in range(len(tps)-1):
        for j in range(int(tps[i]//pas),int(tps[i+1]//pas)):
            n_mean_gillespies[j]+=taille_moyenne[i]
    return nv_temps,n_mean_gillespies

def homogeneisation_des_tbl(tps,etats, pas=pas_glob):
    nv_temps = np.arange(tps[0],tps[-1],pas)
    nv_etats = [etats[0]]
    for i in range(len(tps)-1):
        for j in range(int(tps[i]//pas), int(tps[i+1]//pas)):
            nv_etats.append(etats[i+1])
    nv_etats = np.array(nv_etats)
    return nv_temps, nv_etats

def taille_mean(etats,temps):
    tailles=np.arange(1,etats.shape[1])
    effectifs=etats[:, 1:]
    nb_monomeres=effectifs@tailles
    nb_agregats=effectifs.sum(axis=1)
    
    taille_moyenne=np.divide(nb_monomeres,nb_agregats,out=np.full(len(temps),np.nan),where=nb_agregats>0)
    taille_moyenne[np.isnan(taille_moyenne)] = 0
    return taille_moyenne

def gillespie_data_conv1(tbl_temps, tbl_etats):
    nb_instants, nb_sizes = tbl_etats.shape
    time = np.array([])
    sizes = []
    count = []
    for i in range(1,nb_sizes):
        time = np.concat((time, tbl_temps))
        for j in range(nb_instants-1):
            sizes.append(i)
            count.append(tbl_etats[j,i])
    d = {"time":time,
        "aggregate_size":sizes,
        "count":count}
    print(d)
    print(len(d["time"]))
    print(len(d["aggregate_size"]))
    print(len(d["count"]))
    df = pd.DataFrame(d)
    return df

def compute_simulation(X_initial,
                       k_prime,
                       gamma,
                       j_on,
                       j_off,
                       t_fin,
                       nb_aleatoire=None):
    a, b = simulation_gillespie(X_initial,
                                k_prime,
                                gamma,
                                j_on,
                                j_off,
                                t_fin,
                                nb_aleatoire=None)
    a, b = homogeneisation_des_tbl(a, b, pas = pas_glob)
    df = gillespie_data_conv1(a, b)
    return df
