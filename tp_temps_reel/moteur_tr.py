"""
Moteur de simulation temps réel — E5e Filtrage adaptatif (ESEO)
=================================================================

NE PAS MODIFIER CE FICHIER.

Il joue le rôle de la bibliothèque audio de la Teensy (cours de temps réel de
novembre) : les signaux arrivent par blocs de 128 échantillons et, à chaque
bloc, la méthode update() de votre filtre est appelée. Le moteur :

  * prépare les signaux de chaque étape (entrée x, signal désiré d) ;
  * appelle update(x, d) bloc après bloc, au rythme de l'horloge (temps réel) ;
  * chronomètre chaque appel et affiche la charge CPU : le temps passé dans
    update() divisé par la durée d'un bloc (2,9 ms à 44,1 kHz) ;
  * anime les courbes importantes ;
  * signale les erreurs de programme (exception, mauvais format de sortie).
C'est à vous de juger, sur les courbes, si votre filtre fonctionne.

La charge CPU mesurée est celle de Python sur votre ordinateur, pas celle de
la Teensy : elle sert à comparer des algorithmes et des façons de coder.
"""
import os, sys, time, traceback
import numpy as np
import matplotlib

B = 128                       # taille d'un bloc audio (comme la Teensy)
DOSSIER = os.path.dirname(os.path.abspath(__file__))
NAVY, ROUGE, BLEU, VERT, ORANGE, GRIS = '#1B1336', '#E8473A', '#1A7FC1', '#2E8B57', '#F28C28', '#9A98A6'


def _virgule(v, f='%.3g'):
    return (f % v).replace('.', ',').replace('-', '−')


# =====================================================================================
#  Scénarios
# =====================================================================================
def _h_salle(rng, M, retards, gains, queue=0.05):
    """réponse impulsionnelle « salle » : trajets directs + petite queue décroissante"""
    h = queue * rng.standard_normal(M) * np.exp(-np.arange(M) / (M / 4))
    h[:retards[0]] = 0
    for r, g in zip(retards, gains):
        h[r] = g
    return h


def scenario(etape, rng, tp=4, par=None):
    """renvoie un dictionnaire : fe, x, d, h (fonction n -> vecteur ou None), événements, titre"""
    if tp == 3:
        return _scenario_tp3(etape, rng, par or {})
    return _scenario_tp4(etape, rng)


def _lire_wav(nom):
    from scipy.io import wavfile
    f = os.path.join(DOSSIER, nom)
    if not os.path.exists(f):
        raise FileNotFoundError(nom + " doit être dans le même dossier que ce programme")
    fe, X = wavfile.read(f)
    X = X.astype(float) / (np.iinfo(X.dtype).max + 1 if np.issubdtype(X.dtype, np.integer) else 1)
    return fe, X


def _scenario_tp3(etape, rng, par):
    from scipy.signal import lfilter
    if etape == 1:                                        # même scénario que le TP4, étape 1
        S = _scenario_tp4(1, rng)
        S['titre'] = 'Étape 1 : RLS, identification d\'un système qui change'
        return S
    if etape == 2:                                        # annulation de bruit avec un capteur de référence
        _ = _h_salle(rng, 24, [3, 9, 17], [0.8, -0.35, 0.2]); _ = _h_salle(rng, 24, [5, 12, 20], [0.6, 0.4, -0.25])
        fe, s = _lire_wav('parole.wav')
        if s.ndim > 1: s = s.mean(axis=1)
        N = len(s); n1 = int(6 * fe)
        x = lfilter([1], [1, -0.7], rng.standard_normal(N)); x /= np.std(x)       # source de bruit (référence)
        p1 = _h_salle(rng, 24, [2, 7, 15], [0.9, -0.4, 0.25])                    # chemin source -> micro principal
        p2 = _h_salle(rng, 24, [4, 10, 19], [0.7, 0.45, -0.3])
        b = np.concatenate([lfilter(p1, 1, x)[:n1], lfilter(p2, 1, x)[n1:]])
        g = np.sqrt(np.mean(s ** 2) / np.mean(b ** 2))                          # bruit au niveau de la parole (0 dB)
        b *= g; p1, p2 = g * p1, g * p2
        return dict(fe=fe, x=x, d=s + b, utile=s, h=lambda n: p1 if n < n1 else p2, href=None, T=N / fe,
                    evenements=[(n1 / fe, 'la référence est déplacée')], osc_ms=20, ecoute='tp3_etape2',
                    titre='Étape 2 : RLS, annulation de bruit avec un capteur de référence')
    if etape == 3:                                        # égalisation d'un canal
        fe = 8000; T = 10.0; N = int(T * fe); n1 = int(5 * fe)
        s = rng.choice([-1.0, 1.0], N)
        c1 = np.array([0.4, 1.0, -0.5, 0.25]); c2 = np.array([0.2, 0.8, 0.6, -0.3])
        c1 /= np.linalg.norm(c1); c2 /= np.linalg.norm(c2)
        x = np.concatenate([lfilter(c1, 1, s)[:n1], lfilter(c2, 1, s)[n1:]])
        x += np.sqrt(np.mean(x ** 2) / 10 ** (25 / 10)) * rng.standard_normal(N)   # RSB 25 dB
        D = int(par.get('retard', 0))
        d = np.concatenate([np.zeros(D), s[:N - D]])      # d(n) = s(n - retard)
        return dict(fe=fe, x=x, d=d, h=None, href=None, T=T, symboles=True,
                    canal=lambda n: c1 if n < n1 else c2,
                    evenements=[(n1 / fe, 'le canal change')],
                    titre='Étape 3 : RLS, égalisation d\'un canal (retard %d)' % D)
    raise ValueError('ETAPE doit valoir 1, 2 ou 3')


def _scenario_tp4(etape, rng):
    from scipy.signal import lfilter
    fe = 44100
    h1 = _h_salle(rng, 24, [3, 9, 17], [0.8, -0.35, 0.2])
    h2 = _h_salle(rng, 24, [5, 12, 20], [0.6, 0.4, -0.25])
    S = dict(fe=fe, evenements=[], href=None)

    if etape in (1, 2, 3):
        T = 12.0; N = int(T * fe); n1, n2 = int(4 * fe), int(8 * fe)
        x = rng.standard_normal(N)
        if etape == 1:                                    # le système change à 6 s
            n1 = int(6 * fe)
            d = np.concatenate([lfilter(h1, 1, x)[:n1], lfilter(h2, 1, x)[n1:]])
            hfun = lambda n: h1 if n < n1 else h2
            S['evenements'] = [(n1 / fe, 'le système change')]
            S['titre'] = 'Étape 1 : LMS, identification d\'un système qui change'
        else:                                             # niveau x4 à 4 s, système qui change à 8 s
            x[n1:] *= 4
            d = np.concatenate([lfilter(h1, 1, x)[:n2], lfilter(h2, 1, x)[n2:]])
            hfun = lambda n: h1 if n < n2 else h2
            S['evenements'] = [(n1 / fe, 'niveau ×4'), (n2 / fe, 'le système change')]
            S['titre'] = ('Étape 2 : LMS, le niveau d\'entrée change' if etape == 2
                          else 'Étape 3 : NLMS, le niveau d\'entrée change')
        Pv = np.mean(lfilter(h1, 1, x[:n1]) ** 2) / 10 ** (30 / 10)   # RSB 30 dB au départ
        d = d + np.sqrt(Pv) * rng.standard_normal(N)
        S.update(x=x, d=d, h=hfun, T=T)
        return S

    if etape == 4:
        from scipy.io import wavfile
        from scipy.signal import correlate
        f = os.path.join(DOSSIER, 'measurement_SA.wav')
        if not os.path.exists(f):
            raise FileNotFoundError("measurement_SA.wav doit être dans le même dossier que ce programme")
        fe, X = wavfile.read(f)
        X = X.astype(float) / (np.iinfo(X.dtype).max + 1 if np.issubdtype(X.dtype, np.integer) else 1)
        x, d = X[:, 0], X[:, 1]                 # colonne 0 : excitation du haut-parleur ; colonne 1 : microphone à 1 m
        N = len(x)
        href = correlate(d, x, 'full', method='fft')[N - 1:N - 1 + 4096] / N / np.var(x)
        S.update(fe=fe, x=x, d=d, h=None, href=href, T=N / fe,
                 titre='Étape 4 : NLMS, mesure réelle d\'un haut-parleur')
        return S
    if etape == 5:
        from scipy.io import wavfile
        f = os.path.join(DOSSIER, 'measurement_SA_mob.wav')
        if not os.path.exists(f):
            raise FileNotFoundError("measurement_SA_mob.wav doit être dans le même dossier que ce programme")
        fe, X = wavfile.read(f)
        X = X.astype(float) / (np.iinfo(X.dtype).max + 1 if np.issubdtype(X.dtype, np.integer) else 1)
        x, d = X[:, 1], X[:, 2]                 # colonne 1 : signal envoyé au haut-parleur ; colonne 2 : microphone que l'on recule
        S.update(fe=fe, x=x, d=d, h=None, href=None, T=len(x) / fe,
                 evenements=[(2.7, 'le micro recule'), (17.5, 'micro immobile')],
                 titre='Étape 5 : NLMS, le micro recule pendant la mesure')
        return S
    raise ValueError('ETAPE doit valoir 1, 2, 3, 4 ou 5')


# =====================================================================================
#  Simulation bloc par bloc
# =====================================================================================
class Simulation:
    def __init__(self, S, filtre, parametres):
        self.S, self.f, self.par = S, filtre, parametres
        self.fe = S['fe']; self.N = len(S['x']) // B * B
        self.nb = self.N // B; self.k = 0                       # nombre de blocs traités
        self.Tbloc = B / self.fe
        self.y = np.zeros(self.N); self.e = np.zeros(self.N)
        self.t_blocs = np.zeros(self.nb)                          # temps passé dans update(), par bloc
        self.nmse = np.full(self.nb, np.nan)                      # erreur relative lissée (dB)
        self.ecart = np.full(self.nb, np.nan)                     # ||w - h||² / ||h||² (dB)
        self.mu_eff = np.full(self.nb, np.nan)                    # mu M sigma_x² (LMS)
        self.Ed = self.Ee = self.Px = None
        self.a = np.exp(-self.Tbloc / 0.05)                       # lissage, constante de temps 50 ms
        self.erreur = None; self.diverge = False
        self.err_sym = np.zeros(self.nb)                          # erreurs de décision par bloc (égalisation)

    def fini(self):
        return self.k >= self.nb or self.erreur is not None or self.diverge

    def pas(self):
        """traite un bloc"""
        k = self.k; s = slice(k * B, (k + 1) * B)
        xb, db = self.S['x'][s].copy(), self.S['d'][s].copy()
        t0 = time.perf_counter()
        try:
            res = self.f.update(xb, db)
        except Exception:
            self.erreur = 'Erreur dans update() :\n' + traceback.format_exc(limit=-2); print(self.erreur); return
        self.t_blocs[k] = time.perf_counter() - t0
        if k == 0:
            self.erreur = _verifier_interface(self.f, res, self.par)
            if self.erreur:
                print(self.erreur); return
        y, e = (np.asarray(r, float) for r in res)
        self.y[s], self.e[s] = y, e
        if not np.all(np.isfinite(e)) or np.max(np.abs(e)) > 1e6:
            self.diverge = True
        md, me, mx = np.mean(db ** 2), np.mean(np.nan_to_num(e, posinf=1e12) ** 2), np.mean(xb ** 2)
        if 'utile' in self.S:                                 # annulation de bruit : bruit résiduel e - s
            sb = self.S['utile'][s]
            md, me = np.mean((db - sb) ** 2), np.mean(np.nan_to_num(e - sb, posinf=1e12) ** 2)
        if self.S.get('symboles'):
            self.err_sym[k] = np.sum(np.sign(y) != np.sign(db))
        if self.Ed is None:
            self.Ed, self.Ee, self.Px = md, me, mx
        a = self.a
        self.Ed = a * self.Ed + (1 - a) * md; self.Ee = a * self.Ee + (1 - a) * me; self.Px = a * self.Px + (1 - a) * mx
        self.nmse[k] = 10 * np.log10(max(self.Ee, 1e-30) / max(self.Ed, 1e-30))
        h = self.S['h'](k * B + B - 1) if self.S['h'] is not None else None
        w = np.asarray(getattr(self.f, 'w', np.zeros(1)), float)
        if h is not None and np.all(np.isfinite(w)):
            hh = np.zeros(max(len(w), len(h))); hh[:len(h)] = h
            ww = np.zeros(len(hh)); ww[:len(w)] = w
            self.ecart[k] = 10 * np.log10(max(np.sum((ww - hh) ** 2), 1e-30) / np.sum(hh ** 2))
        if 'mu' in self.par and self.par.get('algo') == 'LMS':
            self.mu_eff[k] = self.par['mu'] * self.par['M'] * mx
        self.k += 1

    def teb(self, fenetre=0.5):
        n = max(1, int(fenetre / self.Tbloc))
        return 100 * np.sum(self.err_sym[max(0, self.k - n):self.k]) / (B * min(n, self.k))

    def ecrire_wav(self):
        """écoute : micro (d) et sortie utile (e), normalisés, dans le dossier du programme"""
        from scipy.io import wavfile
        nom = self.S['ecoute']; noms = []
        for suff, v in (('micro', self.S['d'][:self.k * B]), ('sortie', self.e[:self.k * B])):
            v = np.nan_to_num(v); v = v / (np.max(np.abs(v)) + 1e-12) * 0.9
            f = os.path.join(DOSSIER, '%s_%s.wav' % (nom, suff))
            wavfile.write(f, int(self.fe), (v * 32767).astype(np.int16)); noms.append(os.path.basename(f))
        return noms

    def charge(self, fenetre=0.5):
        """charge CPU moyenne sur la dernière demi-seconde et maximale (en %)"""
        if self.k == 0:
            return 0.0, 0.0
        n = max(1, int(fenetre / self.Tbloc))
        tb = self.t_blocs[max(0, self.k - n):self.k]
        tous = self.t_blocs[1:self.k] if self.k > 1 else tb
        return 100 * np.mean(tb) / self.Tbloc, 100 * np.percentile(tous, 99.5) / self.Tbloc


def _verifier_interface(f, res, par):
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        return 'update() doit renvoyer deux tableaux : return y, e'
    y, e = res
    if np.shape(y) != (B,) or np.shape(e) != (B,):
        return 'update() doit renvoyer y et e de %d échantillons chacun (reçu %s et %s)' % (B, np.shape(y), np.shape(e))
    if not hasattr(f, 'w'):
        return 'le filtre doit ranger ses coefficients dans self.w'
    return None


# =====================================================================================
#  Message de fin : uniquement les erreurs de programme (pas de jugement sur le résultat)
# =====================================================================================
def message_fin(sim):
    if sim.erreur:
        return sim.erreur
    if sim.diverge:
        return 'Simulation arrêtée à t = %s s : l\'erreur est devenue infinie.' % _virgule(sim.k * B / sim.fe, '%.2f')
    return None


# =====================================================================================
#  Animation
# =====================================================================================
class Affichage:
    def __init__(self, sim, etape, fig=None):
        import matplotlib.pyplot as plt
        self.sim, self.etape = sim, etape
        S = sim.S; fe = sim.fe
        plt.rcParams.update({'font.size': 10, 'axes.edgecolor': NAVY, 'text.color': NAVY,
                             'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY})
        self.fig = fig or plt.figure(figsize=(13.5, 7.6))
        g = self.fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.38, wspace=0.28,
                                  left=0.06, right=0.98, top=0.88, bottom=0.11)
        self.fig.suptitle(S['titre'], fontsize=15, fontweight='bold', color=NAVY, x=0.06, ha='left')
        p = sim.par
        txt = 'fe = %s kHz ; blocs de %d échantillons (%s ms)' % (_virgule(fe / 1000), B, _virgule(1000 * B / fe, '%.2f'))
        if 'M' in p: txt += ' ; M = %d' % p['M']
        if 'lam' in p: txt += ' ; λ = %s ; δ = %s' % (_virgule(p['lam'], '%.6g'), _virgule(p.get('delta', 0.01)))
        if 'mu' in p: txt += (' ; pas μ = ' if p.get('algo') == 'LMS' else ' ; pas normalisé μ = ') + _virgule(p['mu'])
        self.fig.text(0.06, 0.925, txt, fontsize=11, color=GRIS)

        # --- oscilloscope
        a = self.ax_osc = self.fig.add_subplot(g[0, :2])
        osc = S.get('osc_ms', 10)
        self.Nosc = int(osc / 1000 * fe); to = np.arange(self.Nosc) / fe * 1000
        self.l_d, = a.plot(to, np.zeros(self.Nosc), color=NAVY, lw=1.2, label='désiré d(n)')
        self.l_y, = a.plot(to, np.zeros(self.Nosc), color=BLEU, lw=1.2, ls='--', label='sortie y(n)')
        self.l_e, = a.plot(to, np.zeros(self.Nosc), color=ROUGE, lw=1.2, label='erreur e(n)')
        a.set_xlim(0, to[-1]); a.set_xlabel('ms (%d dernières millisecondes)' % osc); a.legend(loc='upper right', ncol=3, fontsize=9)
        a.set_title('Oscilloscope', loc='left', fontsize=11); self.yosc = 1.0
        # --- jauge CPU
        a = self.ax_cpu = self.fig.add_subplot(g[0, 2]); a.set_xlim(0, 150); a.set_ylim(0, 1)
        a.set_yticks([]); a.set_xticks([0, 50, 100, 150]); a.set_xlabel('charge CPU de update() (%)')
        a.axvspan(0, 70, color=VERT, alpha=0.12); a.axvspan(70, 100, color=ORANGE, alpha=0.15); a.axvspan(100, 150, color=ROUGE, alpha=0.12)
        a.axvline(100, color=ROUGE, lw=1.5)
        self.b_cpu = a.barh([0.72], [0], height=0.22, color=NAVY)[0]
        self.m_cpu, = a.plot([0, 0], [0.55, 0.89], color=ROUGE, lw=2)
        self.t_cpu = a.text(2, 0.42, '', fontsize=10, va='top')
        self.t_etat = a.text(2, 0.20, '', fontsize=10, va='top', color=GRIS)
        a.set_title('Temps réel', loc='left', fontsize=11)
        # --- courbe d'apprentissage
        a = self.ax_app = self.fig.add_subplot(g[1, 0]); T = sim.nb * B / fe
        tb = (np.arange(sim.nb) + 1) * B / fe; self.tb = tb
        self.l_nmse, = a.plot([], [], color=NAVY, lw=1.3,
                              label='bruit résiduel |e − s|² / |b|²' if 'utile' in S else 'erreur |e|² / |d|²')
        self.l_ecart, = a.plot([], [], color=ROUGE, lw=1.3, label='écart |w − h|² / |h|²')
        a.set_xlim(0, T); a.set_ylim(-60, 15); a.set_xlabel('temps (s)'); a.set_ylabel('dB')
        for te, lab in S['evenements']:
            a.axvline(te, color=GRIS, ls=':', lw=1.2); a.text(te, 12, ' ' + lab, fontsize=8.5, color=GRIS, va='top')
        if S['h'] is None: self.l_ecart.set_label('_')
        a.legend(loc='lower left', fontsize=8.5); a.set_title("Courbe d'apprentissage", loc='left', fontsize=11)
        a.grid(alpha=0.25)
        self.t_mu = a.text(0.98, 0.86, '', transform=a.transAxes, ha='right', va='top', fontsize=9, color=BLEU,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
        # --- coefficients
        a = self.ax_w = self.fig.add_subplot(g[1, 1])
        M = len(np.asarray(sim.f.w)); self.M = M; kk = np.arange(M)
        from matplotlib.collections import LineCollection
        self.lc_w = LineCollection([], colors=NAVY, lw=1.4); a.add_collection(self.lc_w)
        self.tiges = M <= 128
        lab_h = ('chemin vers le micro' if 'utile' in S else 'h (système)') if S['h'] else ('estimation hors ligne' if S['href'] is not None else '_')
        if self.tiges:
            self.p_w, = a.plot(kk, np.zeros(M), 'o', color=NAVY, ms=4, label='w (filtre)')
            self.p_h, = a.plot([], [], 'o', mfc='none', mec=ROUGE, ms=7, mew=1.4, label=lab_h)
        else:
            self.p_h, = a.plot([], [], color=ROUGE, lw=1.0, alpha=0.8, label=lab_h)
            self.p_w, = a.plot(kk, np.zeros(M), color=NAVY, lw=1.0, label='w (filtre)')
        a.axhline(0, color=NAVY, lw=0.8); a.set_xlim(-1, M); a.set_xlabel('k'); a.legend(loc='upper right', fontsize=8.5)
        a.set_title('Coefficients w', loc='left', fontsize=11); self.yw = 0.5
        self.t_pic = a.text(0.02, 0.04, '', transform=a.transAxes, fontsize=9, color=BLEU)
        # --- réponse en fréquence
        a = self.ax_H = self.fig.add_subplot(g[1, 2]); self.nfft = max(1024, 1 << (self.M - 1).bit_length())
        self.fH = np.fft.rfftfreq(self.nfft, 1 / fe) / 1000
        self.l_W, = a.plot(self.fH, np.zeros_like(self.fH), color=NAVY, lw=1.4, label='|W(f)|')
        self.l_H, = a.plot(self.fH, np.full_like(self.fH, np.nan), color=ROUGE, lw=1.2, ls='--',
                           label='canal |C(f)|' if S.get('canal') else ('|H(f)|' if (S['h'] or S['href'] is not None) else '_'))
        self.l_WC, = a.plot(self.fH, np.full_like(self.fH, np.nan), color=VERT, lw=1.4,
                            label='|W(f) C(f)|' if S.get('canal') else '_')
        a.set_xlim(0, fe / 2000); a.set_xlabel('fréquence (kHz)'); a.set_ylabel('dB'); a.legend(loc='lower left', fontsize=8.5)
        a.set_title('Réponse en fréquence', loc='left', fontsize=11); a.grid(alpha=0.25)
        self.tp = sim.par.get('tp', 4)
        if self.tp == 4 and self.etape in (4, 5):
            a.set_xscale('log'); a.set_xlim(0.05, fe / 2000)
        self.t_verdict = self.fig.text(0.06, 0.012, '', fontsize=11, va='bottom', color=ROUGE)
        self.fin_affiche = False
        self.anime = [self.l_d, self.l_y, self.l_e, self.b_cpu, self.m_cpu, self.t_cpu, self.t_etat,
                      self.l_nmse, self.l_ecart, self.t_mu, self.lc_w, self.p_w, self.p_h, self.l_W, self.l_H, self.l_WC, self.t_pic]
        self.anime += [ax.get_legend() for ax in (self.ax_osc, self.ax_app, self.ax_w, self.ax_H)]   # légendes par-dessus
        self.ax_osc.set_ylim(-4, 4); self.ax_w.set_ylim(-1, 1); self.ax_H.set_ylim(-50, 10)
        from matplotlib.ticker import FuncFormatter
        virg = FuncFormatter(lambda v, p: ('%g' % round(v, 6)).replace('.', ',').replace('-', '−'))
        for ax in self.fig.axes:                                   # virgule décimale
            ax.xaxis.set_major_formatter(virg); ax.yaxis.set_major_formatter(virg)
        self.attente = {}

    def _limite(self, cle, ax, m, sym=True):
        """change l'échelle seulement quand c'est nécessaire (1, 2, 5 x 10^k) : renvoie True si elle a changé"""
        lo, hi = ax.get_ylim(); actuel = hi
        if not np.isfinite(m) or m <= 0:
            return False
        if m <= actuel and m > actuel / 4:
            self.attente[cle] = 0; return False
        if m <= actuel:                                    # beaucoup trop grand : attendre ~1 s avant de réduire
            self.attente[cle] = self.attente.get(cle, 0) + 1
            if self.attente[cle] < 25:
                return False
        e = 10 ** np.floor(np.log10(m)); v = next(c * e for c in (1, 2, 5, 10) if c * e >= m)
        ax.set_ylim(-v if sym else lo, v); self.attente[cle] = 0
        return True

    def dessiner(self, retard=0.0):
        """met à jour les données ; renvoie True si une échelle a changé (il faut alors tout redessiner)"""
        sim = self.sim; k = sim.k; rel = False
        if k == 0:
            return False
        n = k * B
        i0 = max(0, n - self.Nosc)
        def seg(v):
            s = v[i0:n]; return np.concatenate([np.zeros(self.Nosc - len(s)), s])
        dd, yy, ee = seg(self.sim.S['d']), seg(sim.y), seg(sim.e)
        rel |= self._limite('osc', self.ax_osc, np.max(np.abs(dd)) * 1.1)
        lim = 10 * self.ax_osc.get_ylim()[1]
        for l, v in ((self.l_d, dd), (self.l_y, yy), (self.l_e, ee)):
            l.set_ydata(np.clip(np.nan_to_num(v), -lim, lim))
        ch, chmax = sim.charge()
        self.b_cpu.set_width(min(ch, 150)); self.b_cpu.set_color(VERT if ch < 70 else (ORANGE if ch < 100 else ROUGE))
        self.m_cpu.set_xdata([min(chmax, 149)] * 2)
        self.t_cpu.set_text('charge : %s %%   (pic %s %%)\nupdate() : %s µs par bloc de %d éch.'
                            % (_virgule(ch, '%.0f'), _virgule(chmax, '%.0f'), _virgule(1e6 * np.mean(sim.t_blocs[max(0, k - 50):k]), '%.0f'), B))
        etat = 'temps simulé : %s s / %s s' % (_virgule(n / sim.fe, '%.1f'), _virgule(sim.nb * B / sim.fe, '%.1f'))
        if ch >= 100: etat += '\nTEMPS RÉEL NON TENU : le son craquerait'
        elif retard > 0.3: etat += '\nretard sur l\'horloge : %s s (affichage)' % _virgule(retard, '%.1f')
        self.t_etat.set_text(etat); self.t_etat.set_color(ROUGE if ch >= 100 else GRIS)
        self.l_nmse.set_data(self.tb[:k], np.clip(sim.nmse[:k], -80, 40))
        self.l_ecart.set_data(self.tb[:k], np.clip(sim.ecart[:k], -80, 40))
        if sim.par.get('algo') == 'RLS':
            lam = sim.par['lam']; txt = 'λ = %s : ' % _virgule(lam, '%.6g')
            txt += ('mémoire infinie' if lam >= 1 else 'mémoire ≈ %d éch. (%s ms)' % (round(1 / (1 - lam)), _virgule(1000 / (1 - lam) / sim.fe, '%.1f')))
            if sim.S.get('symboles'):
                txt += '\nTEB (dernière demi-seconde) : %s %%' % _virgule(sim.teb(), '%.2f')
            self.t_mu.set_text(txt); self.t_mu.set_color(BLEU)
        if not np.isnan(sim.mu_eff[k - 1]):
            v = sim.mu_eff[k - 1]
            self.t_mu.set_text('μ M σx² = %s %s' % (_virgule(v, '%.2f'), '(> 2 : instable)' if v > 2 else '(< 2)'))
            self.t_mu.set_color(ROUGE if v > 2 else BLEU)
        w = np.nan_to_num(np.asarray(sim.f.w, float), posinf=0, neginf=0)
        kk = np.arange(len(w))
        self.p_w.set_data(kk, w)
        if self.tiges:
            self.lc_w.set_segments([[(i, 0), (i, v)] for i, v in zip(kk, w)])
        h = sim.S['h'](n - 1) if sim.S['h'] is not None else (sim.S['href'][:self.M] if sim.S['href'] is not None else None)
        if h is not None:
            self.p_h.set_data(np.arange(len(h)), h)
        if self.tp == 4 and self.etape in (4, 5) and np.max(np.abs(w)) > 0:
            kp = int(np.argmax(np.abs(w)))
            self.t_pic.set_text('pic en k = %d : %s ms, soit %s m (c = 343 m/s)'
                                % (kp, _virgule(1000 * kp / sim.fe, '%.2f'), _virgule(343 * kp / sim.fe, '%.2f')))
        rel |= self._limite('w', self.ax_w, max(np.max(np.abs(w)), np.max(np.abs(h)) if h is not None else 0) * 1.15)
        W = 20 * np.log10(np.abs(np.fft.rfft(w, self.nfft)) + 1e-12); self.l_W.set_ydata(W)
        top = np.max(W)
        if sim.S.get('canal'):
            Cf = np.abs(np.fft.rfft(sim.S['canal'](n - 1), self.nfft))
            self.l_H.set_ydata(20 * np.log10(Cf + 1e-12))
            self.l_WC.set_ydata(20 * np.log10(np.abs(np.fft.rfft(w, self.nfft)) * Cf + 1e-12))
            top = max(top, 6)
        if h is not None:
            H = 20 * np.log10(np.abs(np.fft.rfft(h, self.nfft)) + 1e-12); self.l_H.set_ydata(H)
            top = max(top, np.max(H))
        if np.isfinite(top):
            haut = 10 * np.ceil((top + 3) / 10)
            if abs(haut - self.ax_H.get_ylim()[1]) > 9:
                self.ax_H.set_ylim(haut - 60, haut); rel = True
        if sim.fini() and not self.fin_affiche:
            txt = message_fin(sim)
            if txt:
                self.t_verdict.set_text(txt); print('\n' + txt + '\n')
            elif sim.S.get('ecoute'):
                noms = sim.ecrire_wav()
                txt = 'À écouter : ' + ' et '.join(noms) + ' (dans le dossier du programme)'
                self.t_verdict.set_text(txt); self.t_verdict.set_color(NAVY); print('\n' + txt + '\n')
            self.fin_affiche = True; rel = True
        return rel


# =====================================================================================
#  Lancement
# =====================================================================================
def _parametres(etape, g, tp=4):
    reg = g.get('REGLAGES', {}).get(etape, {})
    if tp == 3:
        p = dict(algo='RLS', tp=3, M=reg.get('M', 32), lam=reg.get('lam', 1.0), delta=reg.get('delta', 0.01),
                 retard=reg.get('retard', 0))
        return p, lambda S: g['RLS'](p['M'], p['lam'], p['delta'])
    if etape in (1, 2):
        p = dict(algo='LMS', M=reg.get('M', 32), mu=reg.get('mu', 0.005))
        return p, lambda S: g['LMS'](p['M'], p['mu'])
    p = dict(algo='NLMS', M=reg.get('M', {3: 32, 4: 128, 5: 512}[etape]), mu=reg.get('mu', 0.1))
    return p, lambda S: g['NLMS'](p['M'], p['mu'])


def _backend_interactif():
    try:                                     # Spyder, Jupyter, IPython : fenêtre séparée
        ip = get_ipython()                   # noqa: F821
        ip.run_line_magic('matplotlib', 'qt')
        return
    except Exception:
        pass
    if matplotlib.get_backend().lower() in ('agg', 'module://matplotlib_inline.backend_inline'):
        for b in ('QtAgg', 'TkAgg'):
            try:
                matplotlib.use(b); return
            except Exception:
                pass


def lancer(etape, g, vitesse=1.0, graine=1, ips=40, tp=4):
    """etape : 1 à 5 ; g : globals() du fichier étudiant ;
    vitesse : 1 = temps réel, 0.1 = ralenti x10, 0 = aussi vite que possible ; ips : images par seconde visées"""
    _backend_interactif()
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(graine)
    par, fabrique = _parametres(etape, g, tp)
    S = scenario(etape, rng, tp, par)
    sim = Simulation(S, fabrique(S), par)
    aff = Affichage(sim, etape)
    fig, can = aff.fig, aff.fig.canvas
    blit = getattr(can, 'supports_blit', False)
    for art in aff.anime:
        art.set_animated(blit)
    etat = dict(t0=None, fond=None, fini=False)

    def sur_dessin(_):                        # après chaque dessin complet : mémoriser le fond, puis les courbes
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
        cible = min(sim.nb, int((maint - etat['t0']) * vitesse * sim.fe / B)) if vitesse > 0 else sim.nb
        while sim.k < cible and not sim.fini() and time.perf_counter() - maint < 0.8 / ips:
            sim.pas()
        retard = (cible - sim.k) * B / sim.fe if vitesse > 0 else 0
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
    fig._minuterie = minuterie                  # garder une référence
    minuterie.start()
    plt.show()
    return sim


def apercu(etape, g, fichier, fps=20, vitesse=1.0, graine=1, duree=None, tp=4):
    """enregistre l'animation dans un fichier (GIF ou MP4), sans fenêtre"""
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    rng = np.random.default_rng(graine)
    par, fabrique = _parametres(etape, g, tp); S = scenario(etape, rng, tp, par)
    sim = Simulation(S, fabrique(S), par); aff = Affichage(sim, etape)
    for art in aff.anime:
        art.set_animated(False)
    par_image = max(1, int(vitesse * sim.fe / B / fps))
    nimg = int(np.ceil(sim.nb / par_image)) + fps * 3
    if duree: nimg = min(nimg, int(duree * fps))
    def image(i):
        for _ in range(par_image):
            if not sim.fini(): sim.pas()
        aff.dessiner(); return []
    FuncAnimation(aff.fig, image, frames=nimg, cache_frame_data=False).save(fichier, fps=fps, dpi=70)
    plt.close(aff.fig)
    return sim
