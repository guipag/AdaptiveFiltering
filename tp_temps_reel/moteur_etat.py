"""
Moteur de simulation temps réel « capteur » — E5e Filtrage adaptatif (ESEO)
============================================================================

NE PAS MODIFIER CE FICHIER (il utilise aussi moteur_tr.py, dans le même dossier).

Un pendule réel est simulé ; un capteur d'angle bruité fournit une mesure d(n)
toutes les dt = 20 ms (50 Hz). À chaque nouvelle mesure, la méthode update(d)
de votre filtre est appelée, au rythme de l'horloge : elle doit mettre à jour
l'état estimé self.w = [angle (rad), vitesse angulaire (rad/s), ...] et, si
possible, sa covariance self.P.

Le moteur chronomètre chaque appel (charge CPU = temps passé dans update()
divisé par dt), anime le pendule vrai et le pendule estimé, l'angle, la vitesse,
l'erreur d'estimation avec la bande à ±2 écarts-types annoncée par le filtre, et
une grandeur propre à chaque étape. Il signale les erreurs de programme ; c'est
à vous de juger, sur les courbes, si votre filtre fonctionne.

Attributs facultatifs lus pour l'affichage : self.k (gain), self.particules et
self.poids (filtre particulaire), self.Rv (R_v estimé), self.w_lisse (estimation
lissée, en retard de self.retard échantillons).
"""
import os, sys, time, traceback
import numpy as np
import matplotlib
from moteur_tr import _virgule, _backend_interactif, NAVY, ROUGE, BLEU, VERT, ORANGE, GRIS

DT = 0.02                       # période d'échantillonnage du capteur (s)
G, LONGUEUR, FROTTEMENT, MASSE = 9.81, 0.4, 0.01, 1.0
RAD = 180 / np.pi


# =====================================================================================
#  Le pendule « réel »
# =====================================================================================
def _derivee(etat, l):
    th, om = etat
    return np.array([om, -(G / l) * np.sin(th) - FROTTEMENT / (MASSE * l ** 2) * om])


def pendule_reel(T, theta0, l_fun=lambda t: LONGUEUR, sous_pas=20):
    """intégration fine (Runge-Kutta 4) de l'équation non linéaire ; renvoie t, theta, omega aux instants n dt"""
    N = int(round(T / DT)) + 1
    t = np.arange(N) * DT
    th, om = np.zeros(N), np.zeros(N)
    e = np.array([theta0, 0.0]); h = DT / sous_pas
    th[0], om[0] = e
    for n in range(1, N):
        l = l_fun(t[n - 1])
        for _ in range(sous_pas):
            k1 = _derivee(e, l); k2 = _derivee(e + h / 2 * k1, l); k3 = _derivee(e + h / 2 * k2, l); k4 = _derivee(e + h * k3, l)
            e = e + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        th[n], om[n] = e
    return t, th, om


def _sigma_rsb(theta, rsb_db):
    return np.sqrt(np.mean((theta * RAD) ** 2) / 10 ** (rsb_db / 10))


# =====================================================================================
#  Scénarios
# =====================================================================================
def scenario(tp, etape, rng):
    T = 20.0
    S = dict(evenements=[], panneau='gain', l=None, Rv_vrai=None)
    if tp == 5:
        theta0 = np.radians(20) if etape == 1 else np.pi / 2
        t, th, om = pendule_reel(T, theta0)
        sv = _sigma_rsb(th, 1.0)
        S.update(titre={1: 'Étape 1 : Kalman linéarisé, pendule lâché à 20°',
                        2: 'Étape 2 : Kalman linéarisé, pendule lâché à 90°',
                        3: 'Étape 3 : Kalman étendu (EKF), pendule lâché à 90°'}[etape],
                 classe={1: 'KalmanLineaire', 2: 'KalmanLineaire', 3: 'EKF'}[etape])
    elif tp == 6:
        theta0 = np.pi / 2
        t, th, om = pendule_reel(T, theta0)
        if etape in (1, 2):
            sv = _sigma_rsb(th, 1.0)
        else:
            sv = 5.0
        S.update(titre={1: 'Étape 1 : Kalman unscented (UKF)', 2: 'Étape 2 : filtre particulaire',
                        3: 'Étape 3 : mesures aberrantes'}[etape],
                 classe={1: 'UKF', 2: 'FiltreParticulaire', 3: 'FiltreParticulaire'}[etape],
                 panneau={1: 'gain', 2: 'neff', 3: 'neff'}[etape])
    elif tp == 7:
        theta0 = np.pi / 2
        if etape == 1:
            t, th, om = pendule_reel(T, theta0); sv = _sigma_rsb(th, 1.0)
            S.update(titre='Étape 1 : lissage à retard fixe', classe='EKFLisseur', panneau='lissage')
        elif etape == 2:
            lf = lambda tt: 0.4 if tt < 10 else 0.3
            t, th, om = pendule_reel(T, theta0, lf); sv = 5.0
            S.update(titre='Étape 2 : estimer la longueur du pendule', classe='EKFAugmente', panneau='longueur',
                     l=np.array([lf(tt) for tt in t]), evenements=[(10.0, 'le fil est raccourci')])
        else:                                       # modèle exact (celui du filtre) secoué par un couple aléatoire
            N = int(round(T / DT)) + 1; t = np.arange(N) * DT
            th, om = np.zeros(N), np.zeros(N); th[0] = theta0
            for n in range(1, N):                   # Euler semi-implicite (stable), comme le modèle du filtre
                om[n] = om[n - 1] - (G / LONGUEUR) * np.sin(th[n - 1]) * DT \
                    - FROTTEMENT / (MASSE * LONGUEUR ** 2) * om[n - 1] * DT + np.sqrt(1e-3) * rng.standard_normal()
                th[n] = th[n - 1] + DT * om[n]
            sv = np.where(t < 10, 5.0, 25.0)
            S.update(titre='Étape 3 : Kalman adaptatif, le capteur se dégrade', classe='EKFAdaptatif', panneau='Rv',
                     Rv_vrai=sv ** 2, evenements=[(10.0, 'le capteur se dégrade')])
    else:
        raise ValueError('tp inconnu')
    N = len(t)
    sv_arr = np.broadcast_to(np.asarray(sv, float), (N,)).copy()
    v = sv_arr * rng.standard_normal(N)
    if tp == 6 and etape == 3:                      # 5 % de mesures aberrantes (écart-type 80°)
        ab = rng.random(N) < 0.05
        v[ab] = 80.0 * rng.standard_normal(ab.sum())
        S['evenements'] = []
    d = th * RAD + v
    S.update(t=t, theta=th, omega=om, d=d, sigma_v=sv_arr, theta0=theta0, T=T, N=N)
    return S


# =====================================================================================
#  Simulation mesure par mesure
# =====================================================================================
class SimEtat:
    def __init__(self, S, filtre):
        self.S, self.f = S, filtre
        N = S['N']; self.N = N; self.n = 1                     # prochaine mesure à traiter
        self.W = np.full((N, 3), np.nan); self.sig = np.full((N, 3), np.nan)
        self.Wl = np.full((N, 2), np.nan)                      # estimation lissée (si fournie)
        self.K = np.full((N, 2), np.nan); self.neff = np.full(N, np.nan); self.Rv = np.full(N, np.nan)
        self.t_mes = np.zeros(N)
        self.erreur = None; self.diverge = False
        self._enregistrer(0)

    def fini(self):
        return self.n >= self.N or self.erreur is not None or self.diverge

    def _enregistrer(self, n):
        f = self.f
        w = np.asarray(f.w, float).ravel()
        self.W[n, :min(3, len(w))] = w[:3]
        P = getattr(f, 'P', None)
        if P is not None:
            dP = np.sqrt(np.maximum(np.diag(np.atleast_2d(P)), 0))
            self.sig[n, :min(3, len(dP))] = dP[:3]
        k = getattr(f, 'k', None)
        if k is not None:
            k = np.asarray(k, float).ravel(); self.K[n, :min(2, len(k))] = k[:2] * RAD
        rho = getattr(f, 'poids', None)
        if getattr(f, 'neff', None) is not None and rho is not None:
            self.neff[n] = float(f.neff) / len(rho)            # N_eff avant rééchantillonnage, fourni par le filtre
        elif rho is not None:
            rho = np.asarray(rho, float); self.neff[n] = 1 / np.sum(rho ** 2) / len(rho)
        rv = getattr(f, 'Rv', None)
        if rv is not None:
            self.Rv[n] = float(rv)
        wl = getattr(f, 'w_lisse', None)
        if wl is not None:
            L = int(getattr(f, 'retard', 0))
            if n - L >= 0:
                self.Wl[n - L] = np.asarray(wl, float).ravel()[:2]
        if not np.all(np.isfinite(w[:2])) or np.max(np.abs(w[:2])) > 1e6:
            self.diverge = True

    def pas(self):
        n = self.n
        t0 = time.perf_counter()
        try:
            self.f.update(float(self.S['d'][n]))
        except Exception:
            self.erreur = 'Erreur dans update() :\n' + traceback.format_exc(limit=-2); print(self.erreur); return
        self.t_mes[n] = time.perf_counter() - t0
        if not hasattr(self.f, 'w'):
            self.erreur = 'le filtre doit ranger son état estimé dans self.w'; print(self.erreur); return
        try:
            self._enregistrer(n)
        except Exception:
            self.erreur = 'Attributs du filtre illisibles :\n' + traceback.format_exc(limit=-1); print(self.erreur); return
        self.n += 1

    def charge(self, fenetre=0.5):
        if self.n <= 1:
            return 0.0, 0.0
        m = max(1, int(fenetre / DT)); tb = self.t_mes[max(1, self.n - m):self.n]
        return 100 * np.mean(tb) / DT, 100 * np.percentile(self.t_mes[1:self.n], 99.5) / DT

    def rms(self, a=0, b=None):
        b = self.n if b is None else b
        if b <= a or np.all(np.isnan(self.W[a:b, 0])):
            return np.nan, np.nan
        e_th = (self.W[a:b, 0] - self.S['theta'][a:b]) * RAD
        e_om = self.W[a:b, 1] - self.S['omega'][a:b]
        return np.sqrt(np.nanmean(e_th ** 2)), np.sqrt(np.nanmean(e_om ** 2))


def message_fin(sim):
    if sim.erreur:
        return sim.erreur
    if sim.diverge:
        return 'Simulation arrêtée à t = %s s : l\'estimation est devenue infinie.' % _virgule(sim.n * DT, '%.2f')
    return None


# =====================================================================================
#  Affichage
# =====================================================================================
class AffichageEtat:
    def __init__(self, sim, tp, etape, par):
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
        self.sim, self.tp, self.etape = sim, tp, etape
        S = sim.S; T = S['T']; t = S['t']
        plt.rcParams.update({'font.size': 10, 'axes.edgecolor': NAVY, 'text.color': NAVY,
                             'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY})
        self.fig = fig = plt.figure(figsize=(13.5, 7.6))
        g = fig.add_gridspec(2, 3, width_ratios=[0.8, 1.2, 1], hspace=0.38, wspace=0.28,
                             left=0.05, right=0.98, top=0.88, bottom=0.11)
        fig.suptitle(S['titre'], fontsize=15, fontweight='bold', color=NAVY, x=0.05, ha='left')
        sv = S['sigma_v']
        txt = 'capteur d\'angle : une mesure toutes les %d ms ; bruit σᵥ = %s°' % (
            round(DT * 1000), _virgule(sv[0], '%.1f') if np.all(sv == sv[0]) else '%s° puis %s' % (_virgule(sv[0], '%.0f'), _virgule(sv[-1], '%.0f')))
        if self.tp == 6 and etape == 3: txt = 'capteur d\'angle : σ = 5°, et 5 % de mesures aberrantes (σ = 80°)'
        txt += ' ; filtre : ' + par['classe'] + ' (' + ', '.join('%s = %s' % (k, _fmt(v)) for k, v in par['reglages'].items()) + ')'
        fig.text(0.05, 0.925, txt, fontsize=10, color=GRIS)
        # --- pendule
        a = self.ax_p = fig.add_subplot(g[0, 0]); a.set_aspect('equal'); a.set_xlim(-1.2, 1.2); a.set_ylim(-1.2, 0.7)
        a.set_xticks([]); a.set_yticks([]); a.set_title('Pendule', loc='left', fontsize=11)
        a.plot([-0.4, 0.4], [0, 0], color=GRIS, lw=3); a.plot([0], [0], 'o', color=NAVY, ms=5)
        self.p_mes, = a.plot([], [], color=GRIS, lw=1.2, alpha=0.7, label='mesure')
        self.p_part = a.scatter([], [], s=6, color=ORANGE, alpha=0.4, label='particules' if self.tp == 6 and etape > 1 else '_')
        self.p_vrai, = a.plot([], [], '-o', color=NAVY, lw=3, ms=14, mfc=BLEU, label='vrai')
        self.p_est, = a.plot([], [], '--o', color=ROUGE, lw=2, ms=10, mfc='none', mew=2, label='estimé')
        a.legend(loc='upper left', fontsize=7.5, ncol=1, borderaxespad=0.3)
        # --- angle
        a = self.ax_th = fig.add_subplot(g[0, 1]); a.set_xlim(0, T)
        lim = np.degrees(S['theta0']) * 1.25 + 2 * np.max(sv); a.set_ylim(-lim, lim)
        self.l_d, = a.plot([], [], '.', color=GRIS, ms=2.5, label='mesure d(n)')
        self.l_th, = a.plot(t, S['theta'] * RAD, color=NAVY, lw=1.2, label='vrai')
        self.l_th.set_data([], [])
        self.l_thl, = a.plot([], [], color=VERT, lw=1.4, label='lissé' if S['panneau'] == 'lissage' else '_')
        self.l_the, = a.plot([], [], color=ROUGE, lw=1.3, label='estimé')
        a.set_ylabel('angle (°)'); a.set_xlabel('temps (s)'); a.legend(loc='upper right', fontsize=8, ncol=4)
        a.set_title('Angle', loc='left', fontsize=11); a.grid(alpha=0.25)
        # --- temps réel
        a = self.ax_cpu = fig.add_subplot(g[0, 2]); a.set_xlim(0, 150); a.set_ylim(0, 1)
        a.set_yticks([]); a.set_xticks([0, 50, 100, 150]); a.set_xlabel('charge CPU de update() (%)')
        a.axvspan(0, 70, color=VERT, alpha=0.12); a.axvspan(70, 100, color=ORANGE, alpha=0.15); a.axvspan(100, 150, color=ROUGE, alpha=0.12)
        a.axvline(100, color=ROUGE, lw=1.5)
        self.b_cpu = a.barh([0.8], [0], height=0.16, color=NAVY)[0]
        self.m_cpu, = a.plot([0, 0], [0.68, 0.92], color=ROUGE, lw=2)
        self.t_cpu = a.text(2, 0.6, '', fontsize=9.5, va='top')
        self.t_err = a.text(2, 0.3, '', fontsize=9.5, va='top', color=NAVY)
        a.set_title('Temps réel', loc='left', fontsize=11)
        # --- vitesse
        a = self.ax_om = fig.add_subplot(g[1, 0]); a.set_xlim(0, T)
        lo = np.max(np.abs(S['omega'])) * 1.3; a.set_ylim(-lo, lo)
        self.l_om, = a.plot([], [], color=NAVY, lw=1.2, label='vraie')
        self.l_oml, = a.plot([], [], color=VERT, lw=1.4, label='lissée' if S['panneau'] == 'lissage' else '_')
        self.l_ome, = a.plot([], [], color=ROUGE, lw=1.3, label='estimée')
        a.set_ylabel('rad/s'); a.set_xlabel('temps (s)'); a.legend(loc='upper right', fontsize=8, ncol=3)
        a.set_title('Vitesse angulaire (jamais mesurée)', loc='left', fontsize=11); a.grid(alpha=0.25)
        # --- erreur et bande
        a = self.ax_e = fig.add_subplot(g[1, 1]); a.set_xlim(0, T)
        le = 1.25 * np.max(sv) if self.tp != 6 or etape != 3 else 30; a.set_ylim(-le, le)
        self.l_bh, = a.plot([], [], color=ROUGE, lw=0.8, alpha=0.5, ls='--', label='± 2 σ annoncés par P')
        self.l_bb, = a.plot([], [], color=ROUGE, lw=0.8, alpha=0.5, ls='--')
        self.l_el, = a.plot([], [], color=VERT, lw=1.1, label='erreur lissée' if S['panneau'] == 'lissage' else '_')
        self.l_e, = a.plot([], [], color=ROUGE, lw=1.1, label='erreur estimé − vrai')
        a.axhline(0, color=NAVY, lw=0.8)
        a.set_ylabel('erreur d\'angle (°)'); a.set_xlabel('temps (s)'); a.legend(loc='upper right', fontsize=8, ncol=2)
        a.set_title('Erreur d\'estimation de l\'angle', loc='left', fontsize=11); a.grid(alpha=0.25)
        # --- panneau propre à l'étape
        a = self.ax_f = fig.add_subplot(g[1, 2]); a.set_xlim(0, T); a.grid(alpha=0.25); a.set_xlabel('temps (s)')
        p = S['panneau']; self.f1, = a.plot([], [], color=NAVY, lw=1.3); self.f2, = a.plot([], [], color=ROUGE, lw=1.3)
        self.f3, = a.plot([], [], color=ROUGE, lw=0.8, ls='--'); self.f4, = a.plot([], [], color=ROUGE, lw=0.8, ls='--')
        if p == 'gain':
            a.set_title('Gain k(n) (× 180/π)', loc='left', fontsize=11); a.set_ylim(0, 1.2)
            self.f1.set_label('k_θ : part de l\'innovation sur l\'angle'); self.f2.set_label('k_ω (rad/s par rad)')
            a.set_yscale('symlog', linthresh=0.01); a.set_ylim(0, 30)
        elif p == 'neff':
            a.set_title('Nombre effectif de particules N_eff / N_p', loc='left', fontsize=11); a.set_ylim(0, 1.05)
            self.f1.set_label('N_eff / N_p (avant rééchantillonnage)'); self.f2.set_label('_')
        elif p == 'Rv':
            a.set_title('Bruit de mesure Rᵥ (deg²)', loc='left', fontsize=11); a.set_yscale('log'); a.set_ylim(5, 3000)
            a.plot(t, S['Rv_vrai'], color=GRIS, lw=1.2, ls=':', label='vrai σᵥ²')
            self.f1.set_label('Rᵥ utilisé par le filtre'); self.f2.set_label('_')
        elif p == 'longueur':
            a.set_title('Longueur du pendule (cm)', loc='left', fontsize=11); a.set_ylim(20, 50)
            a.plot(t, S['l'] * 100, color=GRIS, lw=1.2, ls=':', label='vraie')
            self.f1.set_label('estimée'); self.f2.set_label('_'); self.f3.set_label('± 2 σ')
        elif p == 'lissage':
            a.set_title('Erreur RMS d\'angle (°) depuis le début', loc='left', fontsize=11); a.set_ylim(0, 15)
            self.f1.set_label('filtrage (temps réel)'); self.f2.set_label('lissage (en retard)'); self.f2.set_color(VERT)
        a.legend(loc='upper right', fontsize=8)
        for te, lab in S['evenements']:
            for ax in (self.ax_th, self.ax_om, self.ax_e, self.ax_f):
                ax.axvline(te, color=GRIS, ls=':', lw=1.2)
            self.ax_th.text(te, self.ax_th.get_ylim()[0], ' ' + lab, fontsize=8.5, color=GRIS, va='bottom')
        self.t_verdict = fig.text(0.05, 0.012, '', fontsize=11, va='bottom', color=ROUGE)
        virg = FuncFormatter(lambda v, p: ('%g' % round(v, 6)).replace('.', ',').replace('-', '−'))
        for ax in (self.ax_th, self.ax_cpu, self.ax_om, self.ax_e):
            ax.xaxis.set_major_formatter(virg); ax.yaxis.set_major_formatter(virg)
        self.ax_f.xaxis.set_major_formatter(virg)
        if p not in ('gain', 'Rv'): self.ax_f.yaxis.set_major_formatter(virg)
        self.anime = [self.p_mes, self.p_part, self.p_vrai, self.p_est, self.l_d, self.l_th, self.l_thl, self.l_the,
                      self.b_cpu, self.m_cpu, self.t_cpu, self.t_err, self.l_om, self.l_oml, self.l_ome,
                      self.l_bh, self.l_bb, self.l_el, self.l_e, self.f1, self.f2, self.f3, self.f4]
        self.anime += [ax.get_legend() for ax in (self.ax_p, self.ax_th, self.ax_om, self.ax_e, self.ax_f)]
        self.fin_affiche = False

    def dessiner(self, retard=0.0):
        sim, S = self.sim, self.sim.S; n = sim.n; t = S['t'][:n]
        if n < 2 and not sim.fini():
            return False
        th, om = S['theta'], S['omega']; W = sim.W
        L = 1.0
        def tige(a):
            return [0, L * np.sin(a)], [0, -L * np.cos(a)]
        self.p_vrai.set_data(*tige(th[n - 1]))
        if np.isfinite(W[n - 1, 0]): self.p_est.set_data(*tige(W[n - 1, 0]))
        self.p_mes.set_data(*tige(np.radians(S['d'][n - 1])))
        part = getattr(sim.f, 'particules', None)
        if part is not None and self.tp == 6:
            a = np.asarray(part, float)[:, 0]
            self.p_part.set_offsets(np.c_[L * np.sin(a), -L * np.cos(a)])
        self.l_d.set_data(t, S['d'][:n])
        self.l_th.set_data(t, th[:n] * RAD); self.l_the.set_data(t, W[:n, 0] * RAD)
        self.l_om.set_data(t, om[:n]); self.l_ome.set_data(t, W[:n, 1])
        e = (W[:n, 0] - th[:n]) * RAD
        self.l_e.set_data(t, e)
        self.l_bh.set_data(t, 2 * sim.sig[:n, 0] * RAD); self.l_bb.set_data(t, -2 * sim.sig[:n, 0] * RAD)
        if S['panneau'] == 'lissage':
            self.l_thl.set_data(t, sim.Wl[:n, 0] * RAD); self.l_oml.set_data(t, sim.Wl[:n, 1])
            self.l_el.set_data(t, (sim.Wl[:n, 0] - th[:n]) * RAD)
        ch, chmax = sim.charge()
        self.b_cpu.set_width(min(ch, 150)); self.b_cpu.set_color(VERT if ch < 70 else (ORANGE if ch < 100 else ROUGE))
        self.m_cpu.set_xdata([min(chmax, 149)] * 2)
        self.t_cpu.set_text('charge : %s %%   (pic %s %%)\nupdate() : %s µs par mesure (budget %d ms)\ntemps simulé : %s s / %s s'
                            % (_virgule(ch, '%.1f'), _virgule(chmax, '%.0f'), _virgule(1e6 * np.mean(sim.t_mes[max(1, n - 25):n]), '%.0f'),
                               round(DT * 1000), _virgule(n * DT, '%.1f'), _virgule(S['T'], '%.0f')))
        r_th, r_om = sim.rms(1, n)
        txt = 'erreur RMS depuis le début :\n  angle %s°  (mesure brute : %s°)\n  vitesse %s rad/s' % (
            _virgule(r_th, '%.1f'), _virgule(np.sqrt(np.mean(S['sigma_v'][:n] ** 2)), '%.1f'), _virgule(r_om, '%.2f'))
        if ch >= 100: txt += '\nTEMPS RÉEL NON TENU'
        elif retard > 0.3: txt += '\nretard sur l\'horloge : %s s' % _virgule(retard, '%.1f')
        self.t_err.set_text(txt)
        p = S['panneau']
        if p == 'gain':
            self.f1.set_data(t, sim.K[:n, 0]); self.f2.set_data(t, np.abs(sim.K[:n, 1]))
        elif p == 'neff':
            self.f1.set_data(t, sim.neff[:n])
        elif p == 'Rv':
            self.f1.set_data(t, sim.Rv[:n])
        elif p == 'longueur':
            self.f1.set_data(t, W[:n, 2] * 100)
            self.f3.set_data(t, (W[:n, 2] + 2 * sim.sig[:n, 2]) * 100); self.f4.set_data(t, (W[:n, 2] - 2 * sim.sig[:n, 2]) * 100)
        elif p == 'lissage' and n > 2:
            ef = np.cumsum(np.nan_to_num(e ** 2)) / np.arange(1, n + 1)
            el = (sim.Wl[:n, 0] - th[:n]) * RAD; ok = np.isfinite(el)
            cl = np.cumsum(np.where(ok, el ** 2, 0)) / np.maximum(np.cumsum(ok), 1)
            self.f1.set_data(t, np.sqrt(ef)); self.f2.set_data(t, np.where(np.cumsum(ok) > 0, np.sqrt(cl), np.nan))
        rel = False
        if sim.fini() and not self.fin_affiche:
            txt = message_fin(sim)
            if txt:
                self.t_verdict.set_text(txt); print('\n' + txt + '\n')
            self.fin_affiche = True; rel = True
        return rel


def _fmt(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return '[' + ' ; '.join(_fmt(x) for x in np.ravel(v)) + ']'
    if isinstance(v, bool):
        return 'oui' if v else 'non'
    if isinstance(v, (int, float, np.floating)):
        return _virgule(v, '%.4g')
    return str(v)


# =====================================================================================
#  Lancement
# =====================================================================================
def _fabriquer(tp, etape, g, S):
    reg = dict(g.get('REGLAGES', {}).get(etape, {}))
    classe = reg.pop('classe', S['classe'])
    if classe not in g:
        raise NameError('classe %s introuvable dans votre fichier' % classe)
    w0 = np.array([S['theta0'], 0.0])
    return g[classe](w0, **reg), dict(classe=classe, reglages=reg)


def lancer(tp, etape, g, vitesse=1.0, graine=1, ips=40):
    """tp : 5, 6 ou 7 ; etape ; g : globals() du fichier étudiant ; vitesse : 1 = temps réel, 0 = aussi vite que possible"""
    _backend_interactif()
    import matplotlib.pyplot as plt
    S = scenario(tp, etape, np.random.default_rng(graine))
    filtre, par = _fabriquer(tp, etape, g, S)
    sim = SimEtat(S, filtre)
    aff = AffichageEtat(sim, tp, etape, par)
    fig, can = aff.fig, aff.fig.canvas
    blit = getattr(can, 'supports_blit', False)
    for art in aff.anime:
        art.set_animated(blit)
    etat = dict(t0=None, fond=None, fini=False)

    def sur_dessin(_):
        if not blit:
            return
        etat['fond'] = can.copy_from_bbox(fig.bbox)
        for art in aff.anime:
            fig.draw_artist(art)

    def image():
        if etat['fini']:
            return
        maint = time.perf_counter()
        if etat['t0'] is None:
            etat['t0'] = maint
        cible = min(sim.N, 1 + int((maint - etat['t0']) * vitesse / DT)) if vitesse > 0 else sim.N
        while sim.n < cible and not sim.fini() and time.perf_counter() - maint < 0.8 / ips:
            sim.pas()
        retard = (cible - sim.n) * DT if vitesse > 0 else 0
        rel = aff.dessiner(retard)
        if not blit or rel or etat['fond'] is None:
            can.draw_idle()
        else:
            can.restore_region(etat['fond'])
            for art in aff.anime:
                fig.draw_artist(art)
            can.blit(fig.bbox)
        if sim.fini() and aff.fin_affiche:
            etat['fini'] = True; minuterie.stop()

    can.mpl_connect('draw_event', sur_dessin)
    minuterie = can.new_timer(interval=int(1000 / ips))
    minuterie.add_callback(image)
    fig._minuterie = minuterie
    minuterie.start()
    plt.show()
    return sim


def simuler(tp, etape, g, graine=1):
    """sans affichage : renvoie la simulation terminée (pour les mesures)"""
    S = scenario(tp, etape, np.random.default_rng(graine))
    filtre, par = _fabriquer(tp, etape, g, S)
    sim = SimEtat(S, filtre)
    while not sim.fini():
        sim.pas()
    return sim


def apercu(tp, etape, g, fichier, fps=20, vitesse=1.0, graine=1, duree=None):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    S = scenario(tp, etape, np.random.default_rng(graine))
    filtre, par = _fabriquer(tp, etape, g, S)
    sim = SimEtat(S, filtre); aff = AffichageEtat(sim, tp, etape, par)
    for art in aff.anime:
        art.set_animated(False)
    par_image = max(1, int(vitesse / DT / fps))
    nimg = int(np.ceil(sim.N / par_image)) + fps * 2
    if duree: nimg = min(nimg, int(duree * fps))
    def img(i):
        for _ in range(par_image):
            if not sim.fini(): sim.pas()
        aff.dessiner(); return []
    FuncAnimation(aff.fig, img, frames=nimg, cache_frame_data=False).save(fichier, fps=fps, dpi=70)
    plt.close(aff.fig)
    return sim
