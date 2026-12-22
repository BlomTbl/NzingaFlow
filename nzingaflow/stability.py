# nzingaflow/stability.py
"""
Automatische tijdstap-stabiliteitscontrole en massabalansvalidatie.

CFL-voorwaarde (Courant-Friedrichs-Lewy)
-----------------------------------------
Zorgt ervoor dat geen enkel segment verder dan zijn leiding reist in één stap:
    dt_CFL ≤ min(pipe_length / velocity)

Reactie-stabiliteit
--------------------
Expliciete integratie is stabiel als:
    dt_rxn ≤ 0.1 / k_max    (10× veiligheidsmarge)

Aanbevolen dt = min(dt_CFL, dt_rxn) × safety_factor  (default 0.9)

Massabalans
-----------
Per tijdstap of cumulatief:
    - Totale massa = Σ(C[i,s] · V[i]) over alle actieve segmenten
    - Verwacht na verval: M(t+dt) = M(t) · exp(-k · dt)  (bulk only)
    - Relatieve fout < tol → OK
"""

from __future__ import annotations

import warnings

import numpy as np

# ── Tijdstapcontrole ──────────────────────────────────────────────────────────


def _cfl_times(pipe_length: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """
    Verblijftijd L/v per leiding voor de CFL-controle.

    Elementen met lengte 0 (afsluiters bij include_valves=True, pompen) worden
    genegeerd (inf): een segment kan die niet "overspringen" en ze zouden
    anders dt_CFL = 0 geven, waardoor elke dt als CFL-schending gold.
    """
    v = np.maximum(velocity, 1e-10)
    t = pipe_length / v
    return np.where(pipe_length > 0.0, t, np.inf)


def recommended_dt(
    pipe_length: np.ndarray,  # (n_pipes,) [m]
    velocity: np.ndarray,  # (n_pipes,) [m/s]
    k_bulk: np.ndarray,  # (n_species,) bulk [1/s]
    k_wall_vol: np.ndarray | None = None,  # (n_pipes, n_species) [1/s]
    safety: float = 0.9,
    min_dt: float = 0.1,
    max_dt: float = 3600.0,
) -> float:
    """
    Bereken de maximale stabiele tijdstap.

    Parameters
    ----------
    pipe_length : leidinglengtes [m]
    velocity    : stroomsnelheden [m/s]
    k_bulk      : bulkvervalconstanten per stof [1/s]
    k_wall_vol  : volumetrische wandvervalconstanten [1/s] (optioneel)
    safety      : veiligheidsfactor (0 < safety ≤ 1)
    min_dt      : minimum toegestane tijdstap [s]
    max_dt      : maximum toegestane tijdstap [s]

    Returns
    -------
    dt : aanbevolen tijdstap [s]
    """
    limits = {}

    # CFL: geen segment mag zijn leiding overspringen
    dt_cfl = np.min(_cfl_times(pipe_length, velocity))
    limits["CFL"] = dt_cfl

    # Reactiestabiliteit: 10% verandering per stap als grens
    k_total = np.asarray(k_bulk, dtype=float)
    if k_wall_vol is not None:
        k_total = k_total + np.max(k_wall_vol, axis=0)
    k_max = k_total.max()
    if k_max > 0:
        dt_rxn = 0.1 / k_max
        limits["reaction"] = dt_rxn

    dt_rec = min(limits.values()) * safety

    # Klamp NOOIT boven dt_CFL — ook niet als min_dt > dt_CFL.
    # We klampen wél naar beneden op min_dt zodat de tijdstap niet
    # onrealistisch klein wordt voor praktisch stilstaande leidingen,
    # maar als de CFL-grens zelf al kleiner is dan min_dt, dan is
    # min_dt niet van toepassing en hanteren we de CFL-grens.
    dt_cfl_safe = limits.get("CFL", np.inf) * safety
    effective_min = min(min_dt, dt_cfl_safe)
    dt_rec = float(np.clip(dt_rec, effective_min, max_dt))

    return dt_rec


def check_dt(
    dt: float,
    pipe_length: np.ndarray,
    velocity: np.ndarray,
    k_bulk: np.ndarray,
    k_wall_vol: np.ndarray | None = None,
    warn: bool = True,
) -> dict:
    """
    Controleer of een opgegeven tijdstap stabiel is.

    Returns
    -------
    report : dict met sleutels
        'cfl_ok'      : bool
        'reaction_ok' : bool
        'stable'      : bool  (beide OK)
        'dt_rec'      : float aanbevolen dt
        'cfl_ratio'   : dt / dt_CFL  (< 1 is veilig)
        'violations'  : list[str] beschrijvingen van schendingen
    """
    dt_rec = recommended_dt(
        pipe_length, velocity, k_bulk, k_wall_vol, safety=1.0, min_dt=0.0, max_dt=1e9
    )

    cfl_t = _cfl_times(pipe_length, velocity)
    dt_cfl = np.min(cfl_t)
    cfl_ok = dt <= dt_cfl

    k_total = np.asarray(k_bulk, dtype=float)
    if k_wall_vol is not None:
        k_total = k_total + np.max(k_wall_vol, axis=0)
    k_max = k_total.max()
    dt_rxn = (0.1 / k_max) if k_max > 0 else np.inf
    rxn_ok = dt <= dt_rxn

    violations = []
    if not cfl_ok:
        worst_pipe = int(np.argmin(cfl_t))
        violations.append(
            f"CFL: dt={dt:.1f}s > dt_CFL={dt_cfl:.1f}s "
            f"(worst pipe {worst_pipe}: L={pipe_length[worst_pipe]:.1f}m, "
            f"v={velocity[worst_pipe]:.3f}m/s)"
        )
    if not rxn_ok:
        violations.append(f"Reactie: dt={dt:.1f}s > dt_rxn={dt_rxn:.1f}s (k_max={k_max:.4f}/s)")

    if warn and violations:
        for v in violations:
            warnings.warn(f"Tijdstap instabiliteit: {v}", RuntimeWarning, stacklevel=2)

    return {
        "cfl_ok": cfl_ok,
        "reaction_ok": rxn_ok,
        "stable": cfl_ok and rxn_ok,
        "dt_rec": dt_rec,
        "cfl_ratio": dt / dt_cfl,
        "violations": violations,
    }


# ── Massabalans ───────────────────────────────────────────────────────────────


class MassBalanceTracker:
    """
    Houdt de massabalans bij over de gehele simulatie.

    Volgt:
    - Ingespoten massa per stof (inject_mass)
    - Massa in het systeem (store)
    - Gecumuleerde verdwenen massa via bulkverval
    - Gecumuleerde verdwenen massa via wandreacties
    - Massa bij eindknopen (uit het systeem gevloeid)
    - Massa die via lekkage verdween (record_leakage)
    - Massa in tanks (tank_mass bij report(); tankverval telt als bulkverval)
    - Massawijzigingen door ingrijpen, zoals boosters die bestaande segmenten
      overschrijven (record_injection_mass)

    Gebruik
    -------
        tracker = MassBalanceTracker(n_species=2)
        tracker.record_injection(C_vector, volume)   # bij elke injectie
        tracker.record_step(store, decay_k, dt,
                            k_wall_vol=k_wall_vol,
                            exited_C=exited_C, exited_V=exited_V,
                            decay_loss=(bulk, wall))  # na elke tijdstap
        report = tracker.report(store, tank_mass=tank_mass)
    """

    def __init__(self, n_species: int):
        self.n_species = n_species
        self.injected = np.zeros(n_species)
        self.bulk_decay = np.zeros(n_species)
        self.wall_decay = np.zeros(n_species)
        self.outflow = np.zeros(n_species)
        self.leakage = np.zeros(n_species)
        self.mixing = np.zeros(n_species)
        self._prev_mass = np.zeros(n_species)
        self._step = 0

    def record_injection(self, C_vector, volume: float) -> None:
        """Registreer een injectie-segment."""
        self.injected += np.asarray(C_vector) * volume

    def record_injection_mass(self, mass) -> None:
        """Registreer een massa-wijziging door ingrijpen (bijv. booster die C
        van bestaande segmenten overschrijft). Mag negatief zijn."""
        self.injected += np.asarray(mass, dtype=np.float64)

    def record_tank_decay(self, mass) -> None:
        """Registreer verval in tanks (bulk)."""
        self.bulk_decay += np.asarray(mass, dtype=np.float64)

    def record_mixing(self, mass) -> None:
        """Massaverschil door de knoopmenging (naar debiet gewogen, niet naar het
        volume dat in die stap aankomt). Positief = massa erbij. Over een lange run
        middelt dit grotendeels uit; zie report()['mixing']."""
        self.mixing += np.asarray(mass, dtype=np.float64)

    def record_outflow_mass(self, mass) -> None:
        """Massa die het net verlaat zonder als segment te verdwijnen (verbruik op
        een doorgaande of splitsende knoop)."""
        self.outflow += np.asarray(mass, dtype=np.float64)

    def record_leakage(self, mass) -> None:
        """Registreer massa die via lekkage het systeem verlaat."""
        self.leakage += np.asarray(mass, dtype=np.float64)

    def record_step(
        self,
        store,
        decay_k: np.ndarray,  # (n_species,) bulk [1/s]
        dt: float,
        k_wall_vol: np.ndarray | None = None,  # (n_pipes, n_species) [1/s]
        exited_C: np.ndarray | None = None,  # (n_exit, n_species)
        exited_V: np.ndarray | None = None,  # (n_exit,)
        decay_loss: tuple | None = None,  # (bulk, wall) exact, (n_species,)
    ) -> None:
        """
        Registreer één tijdstap voor de massabalans.

        Parameters
        ----------
        store        : SegmentStore na de tijdstap
        decay_k      : bulkvervalconstanten [1/s]
        dt           : tijdstap [s]
        k_wall_vol   : wandvervalconstanten [1/s] (optioneel)
        exited_C     : concentraties van segmenten die het systeem verlieten
        exited_V     : volumes van die segmenten
        decay_loss   : exact gemeten (bulk, wall) verval deze stap. Als opgegeven
                       worden de schattingen hieronder overgeslagen: die rekenen
                       op de massa van de vorige stap en missen daardoor verval
                       van tussentijds geïnjecteerde massa (en tellen bulk en
                       wand beide over de volle massa, i.p.v. gecombineerd).
        """
        n = store.n
        if n > 0:
            curr_mass = (store.C[:n] * store.volume[:n, np.newaxis]).sum(axis=0)
        else:
            curr_mass = np.zeros(self.n_species)

        if decay_loss is not None:
            self.bulk_decay += np.asarray(decay_loss[0], dtype=np.float64)
            self.wall_decay += np.asarray(decay_loss[1], dtype=np.float64)
        else:
            if self._step == 0:
                self._prev_mass = curr_mass.copy()

            # Schat vervalverliezen via analytische verval
            mass_bulk = self._prev_mass * (1 - np.exp(-decay_k * dt))
            self.bulk_decay += mass_bulk

        if decay_loss is None and k_wall_vol is not None and n > 0:
            # Gebruik _prev_mass als basis voor de schatting (massa vóór de stap),
            # consistent met de bulk-schatting hierboven. De wandreactiesnelheid
            # varieert per leiding, dus we berekenen een gewogen gemiddelde k_wall
            # over alle actieve segmenten en passen dat toe op _prev_mass.
            k_w_seg = k_wall_vol[store.pipe[:n]]  # (n, n_species)
            vol_n = store.volume[:n, np.newaxis]  # (n, 1)
            tot_vol = vol_n.sum()
            if tot_vol > 0:
                k_w_mean = (k_w_seg * vol_n).sum(axis=0) / tot_vol  # (n_species,)
                mass_wall = self._prev_mass * (1 - np.exp(-k_w_mean * dt))
                self.wall_decay += mass_wall

        if exited_C is not None and exited_V is not None and len(exited_V) > 0:
            self.outflow += (exited_C * exited_V[:, np.newaxis]).sum(axis=0)

        self._prev_mass = curr_mass
        self._step += 1

    def current_mass(self, store) -> np.ndarray:
        """Huidige massa in het systeem [mass-eenheid]."""
        n = store.n
        if n == 0:
            return np.zeros(self.n_species)
        return np.asarray((store.C[:n] * store.volume[:n, np.newaxis]).sum(axis=0))

    def report(self, store=None, tank_mass=None) -> dict:
        """
        Geeft een massabalansrapport terug.

        Parameters
        ----------
        store     : SegmentStore voor de massa in segmenten (optioneel)
        tank_mass : (n_species,) massa die nu in tanks zit (optioneel)

        Returns
        -------
        dict met:
            injected      : massa ingespoten per stof (incl. beginmassa en
                            massawijzigingen door boosters)
            in_system     : massa nog in segmenten (als store opgegeven)
            in_tanks      : massa in tanks (als tank_mass opgegeven, anders 0)
            bulk_decay    : gecumuleerd bulkverlies (incl. tankverval)
            wall_decay    : gecumuleerd wandverlies
            outflow       : massa via eindknopen en verbruik op knopen verlaten
            leakage       : massa verloren via lekkage
            mixing        : massaverschil door de knoopmenging (naar debiet gewogen,
                            niet naar het aankomende volume); telt mee als 'in'.
                            Ter vergelijking: |mixing| / injected
            accounted     : in_system + in_tanks + verval + outflow + leakage
            balance_error : |injected + mixing − accounted| / injected per stof
            ok            : True als error < 1% voor alle stoffen
        """
        in_sys = self.current_mass(store) if store is not None else np.zeros(self.n_species)

        in_tanks = (
            np.zeros(self.n_species)
            if tank_mass is None
            else np.asarray(tank_mass, dtype=np.float64)
        )
        accounted = (
            in_sys + in_tanks + self.bulk_decay + self.wall_decay + self.outflow + self.leakage
        )
        total_in = self.injected + self.mixing

        # Relatieve fout per stof
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_err = np.where(
                total_in > 0,
                np.abs(total_in - accounted) / total_in,
                0.0,
            )

        return {
            "injected": self.injected.copy(),
            "in_system": in_sys,
            "in_tanks": in_tanks,
            "bulk_decay": self.bulk_decay.copy(),
            "wall_decay": self.wall_decay.copy(),
            "outflow": self.outflow.copy(),
            "leakage": self.leakage.copy(),
            "mixing": self.mixing.copy(),
            "accounted": accounted,
            "balance_error": rel_err,
            "ok": bool((rel_err < 0.01).all()),
        }

    def reset(self) -> None:
        """Reset alle tellers."""
        self.injected[:] = 0.0
        self.bulk_decay[:] = 0.0
        self.wall_decay[:] = 0.0
        self.outflow[:] = 0.0
        self.leakage[:] = 0.0
        self.mixing[:] = 0.0
        self._prev_mass[:] = 0.0
        self._step = 0
