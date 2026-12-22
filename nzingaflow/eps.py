# nzingaflow/eps.py
from __future__ import annotations

from collections.abc import Callable

import numpy as np


class EPSRunner:
    """
    Extended Period Simulation (EPS) runner voor nzingaflow.

    Kenmerken
    ---------
    - Hydraulische updates elke hyd_dt seconden, en bij hydraulics='eps' ook op
      de eigen momenten van EPANET's tijdsimulatie (tank vol/leeg, control)
    - Automatische CFL-check voor de eerste tijdstap
    - inject_schedule voor tijdvariabele injectie (per knoop, per interval)
    - inject_fn callback voor dynamische injectie
    - Voortgangsmelding met massabalans (verbose=True)
    - time_axis() voor directe plot-as

    Gebruik
    -------
        runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)
        results = runner.run(
            decay_k=np.array([0.001, 0.0]),
            inject_schedule={"R1": [(0, 3600, np.array([1.0, 1.0]))]},
            verbose=True,
        )
        # results.shape == (n_stappen, node_count, n_species)
    """

    def __init__(
        self,
        solver,
        qual_dt: float,
        hyd_dt: float,
        duration: float,
    ):
        self.solver = solver
        self.qual_dt = float(qual_dt)
        self.hyd_dt = float(hyd_dt)
        self.duration = float(duration)
        self._record_every = 1  # wordt door run() gezet; time_axis() gebruikt hem

    def run(
        self,
        decay_k,
        inject_schedule: dict | None = None,
        inject_fn: Callable | None = None,
        booster_schedule: dict | None = None,
        mass_schedule: dict | None = None,
        merge_interval: int = 10,
        merge_tol: float = 1e-6,
        merge_rel_tol: float = 0.0,
        check_cfl: bool = True,
        verbose: bool = False,
        record_every: int = 1,
        merge_span: float | None = 1.0,
        merge_growth: float | None = 2.0,
        split_at_hydraulic_change: bool = True,
    ) -> np.ndarray:
        """
        LET OP — beginwater: zonder aanroep van ``solver.set_initial_quality()``
        zijn de leidingen leeg. Bij knopen met twee of meer instromende leidingen
        verdunt de menging dan met water dat niet als segment bestaat, waardoor
        een vaste hoeveelheid massa verloren gaat (zie tests/test_validatie_numeriek.py).
        Roep daarom ``set_initial_quality()`` aan, ook bij beginconcentratie 0.

        Voer de volledige EPS-simulatie uit.

        Parameters
        ----------
        decay_k          : (n_species,) bulkvervalconstanten [1/s]
        inject_schedule  : {knoopnaam: [(t_start, t_end, C_vector), ...]}
                           Injectievolume = debiet × qual_dt per tijdstap.
        inject_fn        : callable(t: float, solver) — dynamische injectie.
                           Heeft voorrang boven inject_schedule.
        booster_schedule : {knoopnaam: [(t_start, t_end, C_set, flow_frac), ...]}
                           Booster-injectie: stel concentratie in op vaste waarde
                           op de opgegeven knoop. C_set[s] < 0 = stof s ongewijzigd.
                           flow_frac is optioneel (default 1.0).
        mass_schedule    : {knoopnaam: [(t_start, t_end, mass_flux_vec), ...]}
                           EPANET-MSX MASS-bron: injecteer een vaste massaflux
                           [eenheid/s] ongeacht het actuele debiet.
                           mass_flux_vec : (n_species,) massaflux per stof [eenheid/s].
                           De geinjekteerde massa per tijdstap = mass_flux * qual_dt.
                           Bij Q_out = 0 wordt de injectie overgeslagen.
        merge_interval   : segmentmerging elke N stappen
        merge_tol        : concentratietolerantie voor merging [mg/L]
        merge_rel_tol    : relatieve concentratietolerantie voor merging (0 = uit)
        check_cfl        : CFL-check op eerste tijdstap
        verbose          : print voortgang + massabalans elke 10%
        merge_span       : maximale positiespreiding van een samen te voegen paar, in
                           veelvouden van v·dt (standaard 1,0). ``None`` = geen
                           beperking: veel minder segmenten, maar een grotere
                           aankomsttijdfout (zie README).
        merge_growth     : ook samenvoegen zodra het aantal segmenten sinds de laatste
                           merge met deze factor is gegroeid (standaard 2,0; None = uit),
                           zie NzingaFlowSolver.step().
        split_at_hydraulic_change : (hydraulics='eps') valt een EPANET-moment (tank vol
                           of leeg, schakelende control) midden in een kwaliteitsstap,
                           dan wordt die stap daar gesplitst: eerst tot het moment met
                           de oude hydraulica, dan de rest met de nieuwe. Zonder dit
                           gaan de nieuwe debieten pas in bij de volgende stap (tot
                           qual_dt te laat). Standaard True.
        record_every     : bewaar alleen de toestand na elke n-de kwaliteitsstap
                           (standaard 1 = elke stap). De resultaatmatrix kost
                           stappen × knopen × n_species × 8 byte; bij een kleine
                           kwaliteitsstap is dat het grootste deel van het geheugen
                           (24 h bij 15 s op 27.000 knopen: 1,2 GB). Voor uurwaarden:
                           ``record_every=int(3600 / qual_dt)``. Stappen die geen
                           volledig interval vormen worden niet bewaard.

        Returns
        -------
        results : (n_stappen // record_every, node_count, n_species)
        """
        if int(record_every) != record_every or record_every < 1:
            raise ValueError(
                f"record_every moet een geheel getal >= 1 zijn, kreeg {record_every!r}"
            )
        record_every = int(record_every)
        self._record_every = record_every
        decay_k = np.asarray(decay_k, dtype=np.float64)
        inject_schedule = inject_schedule or {}
        booster_schedule = booster_schedule or {}
        mass_schedule = mass_schedule or {}
        n_steps = self._n_steps()
        results = np.zeros(
            (n_steps // record_every, self.solver.node_count, self.solver.n_species),
            dtype=np.float64,
        )

        t = 0.0
        next_hyd = 0.0
        verbose_every = max(1, n_steps // 10)

        next_change = getattr(self.solver, "next_hydraulic_change", None)
        for step in range(n_steps):
            # Hydraulica bijwerken: elke hyd_dt, en (hydraulics='eps') ook zodra de
            # EPANET-periode afloopt (EPANET voegt momenten in als een tank vol of
            # leeg raakt of een control schakelt).
            nc = next_change() if next_change is not None else None
            if t >= next_hyd or (nc is not None and t >= nc):
                self.solver.update_hydraulics(simtime=int(t))
                while next_hyd <= t:
                    next_hyd += self.hyd_dt

            # Injectie
            if inject_fn is not None:
                inject_fn(t, self.solver)
            elif inject_schedule:
                self._apply_schedule(t, inject_schedule)

            # Booster-injectie
            if booster_schedule:
                self._apply_booster(t, booster_schedule)

            # MASS-bron injectie
            if mass_schedule:
                self._apply_mass_schedule(t, mass_schedule)

            # Kwaliteitstijdstap (zo nodig gesplitst op een EPANET-moment)
            step_kw = dict(
                decay_k=decay_k,
                merge_interval=merge_interval,
                merge_tol=merge_tol,
                merge_rel_tol=merge_rel_tol,
                merge_span=merge_span,
                merge_growth=merge_growth,
            )
            t_end = t + self.qual_dt
            nc = next_change() if (split_at_hydraulic_change and next_change is not None) else None
            if nc is not None and t + 1e-6 < nc < t_end - 1e-6:
                self.solver.step(dt=nc - t, check_cfl=(check_cfl and step == 0), **step_kw)
                self.solver.update_hydraulics(simtime=int(round(nc)))
                node_C = self.solver.step(dt=t_end - nc, check_cfl=False, **step_kw)
            else:
                node_C = self.solver.step(
                    dt=self.qual_dt, check_cfl=(check_cfl and step == 0), **step_kw
                )
            if (step + 1) % record_every == 0:
                results[(step + 1) // record_every - 1] = node_C
            t += self.qual_dt

            # Voortgang
            if verbose and (step + 1) % verbose_every == 0:
                mb = self.solver.mass_balance()
                mb_str = ""
                if mb:
                    err = mb["balance_error"]
                    mb_str = f"  massafout={err.max() * 100:.3f}%"
                print(
                    f"  EPS {100 * (step + 1) / n_steps:5.1f}%  "
                    f"t={t / 3600:.2f}h  segs={self.solver.segments.n}"
                    f"{mb_str}"
                )

        return results

    def _apply_booster(self, t: float, booster_schedule: dict) -> None:
        """
        Verwerk booster-injectieschema voor tijdstip t.

        Schema-formaat:
            {knoopnaam: [(t_start, t_end, C_set),               ...]}
          of
            {knoopnaam: [(t_start, t_end, C_set, flow_frac),    ...]}

        C_set[s] < 0 laat stof s ongewijzigd.
        """
        for node_uid, intervals in booster_schedule.items():
            for interval in intervals:
                t_start, t_end = interval[0], interval[1]
                if not (t_start <= t < t_end):
                    continue
                C_set = np.asarray(interval[2], dtype=np.float64)
                flow_frac = float(interval[3]) if len(interval) > 3 else 1.0
                self.solver.booster_inject(node_uid, C_set, flow_frac=flow_frac)

    def _apply_schedule(self, t: float, schedule: dict) -> None:
        """
        Verwerk injectieschema voor tijdstip t.

        Maakt gebruik van solver.inject() zodat de injectie proportioneel
        wordt verdeeld over alle uitgaande leidingen (bug-fix t.o.v. eerdere
        versie die alleen de leiding met het hoogste debiet bediende).
        """
        flow, _ = self.solver._get_hydraulics()
        for node_uid, intervals in schedule.items():
            for t_start, t_end, C_vec in intervals:
                if not (t_start <= t < t_end):
                    continue
                node_idx = self.solver.node_index.get(node_uid)
                if node_idx is None:
                    raise self.solver._unknown_node(node_uid, "inject_schedule: ")
                out = self.solver._node_outpipes.get(node_idx, [])
                if not out:
                    continue
                # Totaalvolume = som van (debiet × qual_dt) voor alle uitgaande leidingen
                tot_flow = sum(flow[p] for p in out)
                vol_total = max(tot_flow * self.qual_dt, 0.0)
                if vol_total > 0:
                    C_arr = np.asarray(C_vec, dtype=np.float64)
                    self.solver.inject(node_uid, C_arr, vol_total)
                # vol_total == 0: geen debiet op dit tijdstip, injectie overgeslagen

    def _apply_mass_schedule(self, t: float, mass_schedule: dict) -> None:
        """
        Verwerk MASS-bronnenschema voor tijdstip t.

        Implementeert de EPANET-MSX MASS-bron: een vaste massaflux [eenheid/s]
        ongeacht het actuele debiet.  De geinjekteerde massa per tijdstap is
        mass_flux * qual_dt, verdeeld over alle uitgaande leidingen naar rato
        van het debiet.

        Schema-formaat:
            {knoopnaam: [(t_start, t_end, mass_flux_vec), ...]}

        mass_flux_vec : (n_species,) massaflux per stof [eenheid/s]
            De eenheid is dezelfde als de concentratie-eenheid maal m³/s,
            bijv. mmol/s als concentraties in mmol/L worden uitgedrukt.

        Bij Q_out = 0: injectie overgeslagen (water staat stil).
        """
        flow, _ = self.solver._get_hydraulics()
        dt = self.qual_dt

        for node_uid, intervals in mass_schedule.items():
            for t_start, t_end, mass_flux_vec in intervals:
                if not (t_start <= t < t_end):
                    continue

                node_idx = self.solver.node_index.get(node_uid)
                if node_idx is None:
                    raise self.solver._unknown_node(node_uid, "mass_schedule: ")
                out = self.solver._node_outpipes.get(node_idx, [])
                if not out:
                    continue

                # Totaal uitstromend debiet [m³/s]
                Q_out = sum(float(flow[p]) for p in out)
                if Q_out < 1e-12:
                    continue  # stilstand: injectie overgeslagen

                # Massa deze tijdstap [eenheid] = flux [eenheid/s] * dt [s]
                M_dt = np.asarray(mass_flux_vec, dtype=np.float64) * dt

                # Injectie als segment met volume = Q_out * dt [m³]
                # Concentratie [eenheid/L] = massa / (volume * 1000 L/m³)
                V_inj = Q_out * dt
                C_inj = M_dt / (V_inj * 1000.0)

                self.solver.inject(node_uid, C_inj, volume=V_inj)

    def _n_steps(self) -> int:
        """
        Aantal kwaliteitstijdstappen. int(duration/qual_dt) kapte af op
        floating-point-ruis (0.3 / 0.1 = 2.9999999999999996 → 2 stappen);
        nu wordt eerst op 1e-9 relatief afgerond.
        """
        return int(np.floor(self.duration / self.qual_dt + 1e-9))

    def time_axis(self, unit: str = "s") -> np.ndarray:
        """
        Tijdas van simulatieresultaten. unit: 's', 'min' of 'h'.

        results[i] is de toestand ná kwaliteitstijdstap i, dus op
        t = (i + 1)·qual_dt (niet i·qual_dt). Met ``record_every=n`` in run() is
        results[i] de toestand op t = (i + 1)·n·qual_dt; de as volgt de laatste run().
        """
        n = self._record_every
        t = (np.arange(self._n_steps() // n) + 1) * (self.qual_dt * n)
        return t / {"s": 1, "min": 60, "h": 3600}.get(unit, 1)

    def to_dataframe(
        self,
        results: np.ndarray,
        species: int | str = 0,
        nodes: list[str] | None = None,
        unit: str = "h",
    ):
        """
        Zet het resultaat van run() om naar een pandas DataFrame.

        Rijen = tijd (as uit time_axis(unit), index-naam 'tijd [unit]'),
        kolommen = knoopnamen. ``species`` is een index of, als de solver
        soortnamen heeft (MSX), een naam. ``nodes`` beperkt de kolommen.

        Vereist pandas: ``pip install nzingaflow[pandas]``.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - afhankelijk van installatie
            raise ImportError(
                "to_dataframe() vereist pandas. Installeer met: pip install nzingaflow[pandas]"
            ) from exc

        results = np.asarray(results)
        if results.ndim != 3:
            raise ValueError(
                f"results moet de 3-D array van run() zijn (tijd, knoop, stof), "
                f"niet vorm {results.shape}"
            )
        t = self.time_axis(unit)
        if results.shape[0] != t.size:
            raise ValueError(
                f"results heeft {results.shape[0]} tijdstappen, de tijdas van de laatste "
                f"run() {t.size}; geef het resultaat van de laatste run() mee"
            )
        if isinstance(species, str):
            names = list(getattr(self.solver, "species_names", None) or [])
            if not names:
                raise KeyError(
                    f"stof {species!r}: deze solver heeft geen soortnamen; geef een index"
                )
            if species not in names:
                raise KeyError(f"onbekende stof {species!r}; beschikbaar: {names}")
            species = names.index(species)
        if not 0 <= int(species) < results.shape[2]:
            raise IndexError(f"species={species} buiten bereik 0..{results.shape[2] - 1}")
        names_all = list(self.solver.node_names)
        if nodes is None:
            cols = list(range(len(names_all)))
            labels = names_all
        else:
            idx = self.solver.node_index
            cols = []
            for n in nodes:
                if n not in idx:
                    raise self.solver._unknown_node(n, "to_dataframe: ")
                cols.append(idx[n])
            labels = list(nodes)
        df = pd.DataFrame(results[:, cols, int(species)], index=t, columns=labels)
        df.index.name = f"tijd [{unit}]"
        return df

    def __repr__(self) -> str:
        return (
            f"<EPSRunner qual_dt={self.qual_dt}s hyd_dt={self.hyd_dt}s "
            f"duration={self.duration / 3600:.1f}h>"
        )
