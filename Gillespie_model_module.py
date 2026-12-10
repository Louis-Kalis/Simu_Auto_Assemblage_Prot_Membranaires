#import des bibiothèques
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
from matplotlib.colors import Normalize
from pathlib import Path

pas_glob = 1e-2

def evenements_possibles(X,k_prime,gamma,j_on,j_off):
    """liste dans un dictionnaire tous les évènements possibles qui peuvent arriver au temps d'après
    en fonction de l'état du système au temps d'avant.

    Paramètres :
        X : état du système
        k_prime,gamma,j_on,j_off :paramètres

    Retourne :
        dictionnaire : clés = (évènement possible, agrégat engagé 1, agrégat engagé 2), valeur = propension de l'évènement.
    """
    n_max=len(X)-1
    #M_mtn=np.arange(len(X))@X
    M_mtn=1e3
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
    """Fonction qui tire le temps d'après
    
        Paramètres :
            a_total : somme de toutes les propensions
    
        Retourne :
            le temps du prochain évènement.
    """
    return rng.exponential(1/a_total)

def pas_gillespie(X,k_prime,gamma,j_on,j_off,nb_aleatoire=None):
    """Fonction réalise un pas de Gillespie
        
        Paramètres :
            X : état du système
            k_prime,gamma,j_on,j_off : paramètres
        
            Retourne :
                dt : le temps du pas
                evenement : l'évènement qui s'est passé
                X_suivant : l'état du système après le pas
    """
    rng=np.random.default_rng(nb_aleatoire)
    evenements=evenements_possibles(X,k_prime,gamma,j_on,j_off)
    cles=list(evenements)
    poids=np.array(list(evenements.values()),dtype=float)
    a_total=poids.sum()
    if a_total==0:
        return np.inf, None, X.copy()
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
    """Fonction réalise un pas de Gillespie
            
        Paramètres :
            X_initial : état du système
            k_prime,gamma,j_on,j_off : paramètres
            t_fin : temps final de la simulation
            
        Retourne :
            temps : tableau de tous les temps de la simulation 
            etat_systm : tableau de tous les états du système à tous les temps
        """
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
    """ trace l'histogramme de la distribution des tailles des agrégats dans le système"""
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

def tracer_nb_agregats_temps(etats,temps):
    """trace le nombre d'agrégat de taille n au cours du temps tout n et trace la taille moyenne de l'agregat au cours du temps"""
    tailles=np.arange(1,etats.shape[1])
    effectifs=etats[:, 1:]
    nb_monomeres=effectifs@tailles
    M=nb_monomeres[0]
    nb_agregats=effectifs.sum(axis=1)
    concentrations=effectifs
    taille_moyenne=np.divide(nb_monomeres,nb_agregats,out=np.full(len(temps),np.nan),where=nb_agregats>0)

    fig,(ax_c,ax_m)=plt.subplots(2,1,figsize=(10,7),sharex=True)

    for n,concentration in zip(tailles,concentrations.T):
        ax_c.step(temps,concentration,where="post",label=f"n={n}")

    ax_c.set_ylabel(r"$N_n(t)$")

    ax_m.step(temps, taille_moyenne, where="post")
    ax_m.set_xlabel("Temps (s)")
    ax_m.set_ylabel(r"Taille moyenne $\bar{n}$")
    return fig, (ax_c, ax_m)

def tracer_conservation__matiere(etats,temps):
    """trace la quantité de matière dans le système au cours du temps"""
    tailles=np.arange(1,etats.shape[1])
    effectifs=etats[:, 1:]
    nb_monomeres=effectifs@tailles
    M=nb_monomeres[0]
    nb_agregats=effectifs.sum(axis=1)
    concentrations=effectifs/M
    taille_moyenne=np.divide(nb_monomeres,nb_agregats,out=np.full(len(temps),np.nan),where=nb_agregats>0)

    plt.figure()
    plt.step(temps, nb_monomeres, where="post")
    plt.xlabel("Temps (s)")
    plt.ylabel(r"$N_{tot}$")
    plt.show()

def tracer_nombre_agregat(etats,temps):
    """trace le nombre d'agrégats au cours du temps"""
    tailles=np.arange(1,etats.shape[1])
    effectifs=etats[:, 1:]
    nb_monomeres=effectifs@tailles
    M=nb_monomeres[0]
    nb_agregats=effectifs.sum(axis=1)
    concentrations=effectifs/M
    taille_moyenne=np.divide(nb_monomeres,nb_agregats,out=np.full(len(temps),np.nan),where=nb_agregats>0)

    plt.figure()
    plt.step(temps, nb_agregats, where="post")
    plt.xlabel("Temps (s)")
    plt.ylabel(r"Nombre d'agrégats")
    plt.show()


def homogeneisation_des_tbl(tps, etats, pas=pas_glob):
    """Rééchantillonne une trajectoire de Gillespie sur une grille commune"""
    nv_temps = np.arange(tps[0], tps[-1], pas)
    nv_temps = np.append(nv_temps[nv_temps < tps[-1]], tps[-1])
    indices = np.searchsorted(tps, nv_temps, side="right") - 1
    return nv_temps, etats[indices]

def taille_mean(etats,temps,valeur_si_vide=0):
    tailles=np.arange(1,etats.shape[1])
    effectifs=etats[:, 1:]
    nb_monomeres=effectifs@tailles
    nb_agregats=effectifs.sum(axis=1)

    return np.divide(nb_monomeres,nb_agregats,out=np.full(len(temps), valeur_si_vide, dtype=float),where=nb_agregats > 0,)

def gillespie_data_conv1(tbl_temps, tbl_etats):
    '''
    fonction qui transforme les tableaux de temps parcourus et d'états du système en un dataframe
    
    Paramètres :
        tbl_temps : tableau des temps de la simulation
        tbl_etats : tableau des états du système à chaque temps

    Retourne :
        df : dataframe avec tous les agrégats, leur taille et le temps auquel ils existent
    '''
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

def gillespie_data_conv2(tbl_temps, tbl_etats):
    '''
        fonction qui transforme les tableaux de temps parcourus et d'états du système en un dataframe
        
        Paramètres :
            tbl_temps : tableau des temps de la simulation
            tbl_etats : tableau des états du système à chaque temps
    
        Retourne :
            df : dataframe avec tous les agrégats, leur taille et le temps auquel ils existent
    '''
    nb_instants, nb_colonnes = tbl_etats.shape
    tailles = np.arange(1, nb_colonnes)

    return pd.DataFrame({
        "time": np.tile(tbl_temps, len(tailles)),
        "aggregate_size": np.repeat(tailles, nb_instants),
        "count": tbl_etats[:, 1:].T.ravel(),
    })
    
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
                                nb_aleatoire=nb_aleatoire)
    a, b = homogeneisation_des_tbl(a, b, pas = pas_glob)
    df = gillespie_data_conv2(a, b)
    return df

def statistiques_gillespie(X_initial,k_prime,gamma,j_on,j_off,t_fin,nb_realisations=5,pas=None,nb_aleatoire=None,tracer=True):
    """Calcule et trace les moyennes et écarts-types entre réalisations."""
    if nb_realisations<2:
        raise ValueError("Il faut au moins deux réalisations.")
    if pas is None:
        pas=t_fin/1000 if t_fin>0 else pas_glob

    rng=np.random.default_rng(nb_aleatoire)
    tailles=np.arange(1,len(X_initial))
    trajectoires=[]
    tailles_moyennes=[]

    for _ in range(nb_realisations):
        temps_bruts,etats_bruts=simulation_gillespie(X_initial,k_prime,gamma,j_on,j_off,t_fin,nb_aleatoire=rng)
        temps,etats=homogeneisation_des_tbl(temps_bruts,etats_bruts,pas=pas)
        trajectoires.append(etats[:,1:])
        tailles_moyennes.append(taille_mean(etats,temps,valeur_si_vide=np.nan))

    # Axes du tableau : réalisation, temps, taille.
    effectifs=np.stack(trajectoires)
    populations={
        "N_n":effectifs,
        "nb_agregats":effectifs.sum(axis=2),
        "masse":effectifs@tailles,
    }

    stats={"temps":temps,"tailles":tailles}
    for nom,valeurs in populations.items():
        stats[nom]={
            "moyenne":valeurs.mean(axis=0),
            "ecart_type":valeurs.std(axis=0,ddof=1),
        }

    # Moyenne et écart-type des tailles moyennes entre réalisations.
    tailles_moyennes=np.stack(tailles_moyennes)
    nb_valides=np.sum(~np.isnan(tailles_moyennes),axis=0)
    moyenne_taille=np.full(len(temps),np.nan)
    ecart_type_taille=np.full(len(temps),np.nan)
    avec_moyenne=nb_valides>=1
    avec_ecart_type=nb_valides>=2

    moyenne_taille[avec_moyenne]=np.nanmean(
        tailles_moyennes[:,avec_moyenne],axis=0,
    )
    ecart_type_taille[avec_ecart_type]=np.nanstd(
        tailles_moyennes[:,avec_ecart_type],axis=0,ddof=1,
    )
    stats["taille_moyenne"]={
        "moyenne":moyenne_taille,
        "ecart_type":ecart_type_taille,
    }

    if not tracer:
        return stats

    # Histogrammes au début, vers le milieu et à la fin.
    moyenne=stats["N_n"]["moyenne"]
    ecart_type=stats["N_n"]["ecart_type"]
    indices=np.unique([0,(len(temps)-1)//2,len(temps)-1])

    fig_hist,axes=plt.subplots(
        len(indices),1,figsize=(10,2.6*len(indices)),
        sharex=True,squeeze=False,layout="constrained",
    )
    for ax,i in zip(axes[:,0],indices):
        ax.bar(tailles,moyenne[i],yerr=ecart_type[i],capsize=2)
        ax.set_title(f"t = {temps[i]:.3g} s")
        ax.set_ylabel(r"$N_n$ moyen")
        ax.set_ylim(bottom=0)
    axes[-1,0].set_xlabel("Taille n")

    # Une courbe par taille observée, avec une bande d'écart-type.
    fig_tailles,ax=plt.subplots(figsize=(11,5),layout="constrained")

    for n,courbe,sigma in zip(tailles,moyenne.T,ecart_type.T):
        if not np.any(courbe>0):
            continue

        label=f"n = {n}" if n<=10 else "_nolegend_"
        ligne,=ax.step(temps,courbe,where="post",label=label)
        ax.fill_between(
            temps,np.maximum(courbe-sigma,0),courbe+sigma,
            step="post",color=ligne.get_color(),alpha=0.15,linewidth=0,
        )

    ax.set_xlabel("Temps (s)")
    ax.set_ylabel(r"$N_n$")
    ax.set_title("Moyenne ± un écart-type entre réalisations")
    ax.set_ylim(bottom=0)

    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            title="Taille de l’agrégat",
            loc="upper left",
            bbox_to_anchor=(1.02,1),
        )

    # Nombre total d'agrégats, masse et taille moyenne.
    fig_totaux,axes=plt.subplots(
        3,1,figsize=(10,8),sharex=True,layout="constrained",
    )
    for ax,nom,label,borne_basse in zip(
        axes,
        ("nb_agregats","masse","taille_moyenne"),
        (
            r"$N_{tot}$",
            r"Monomères libres ou liés",
            r"$\bar{n}$",
        ),
        (0,0,1),
    ):
        mu=stats[nom]["moyenne"]
        sigma=stats[nom]["ecart_type"]

        ligne,=ax.step(temps,mu,where="post")
        ax.fill_between(
            temps,np.maximum(mu-sigma,borne_basse),mu+sigma,
            step="post",color=ligne.get_color(),alpha=0.2,
        )
        ax.set_ylabel(label)

    axes[-1].set_xlabel("Temps (s)")

    stats["figures"]={
        "histogrammes":fig_hist,
        "par_taille":fig_tailles,
        "totaux":fig_totaux,
    }
    return stats