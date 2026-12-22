# nzingaflow/solver.py
"""
NzingaFlowSolver: volledige LTA-solver gekoppeld aan EPANET via epynet.

Nieuw in deze versie
---------------------
- Wandreacties via twee-film-model (k_wall per leiding per stof)
- Tank-knoopmodel (CSTR, impliciet Euler)
- Automatische CFL-tijdstapcontrole
- Massabalansregistratie via MassBalanceTracker
- Pipe-overgang via vectorized routing (node_type/node_out0 cache)
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


def _read_tank_mix_models(inp_path: str) -> dict:
    """
    Lees het [MIXING]-blok van een .inp: {tanknaam: model} (model in hoofdletters).

    MIXED (CSTR) en FIFO/LIFO worden ondersteund; 2COMP wordt hier gelezen zodat
    de solver kan waarschuwen dat dat model als MIXED wordt gerekend.
    """
    models: dict = {}
    try:
        with open(inp_path, encoding="utf-8", errors="replace") as fh:
            in_sec = False
            for raw in fh:
                line = raw.split(";", 1)[0].strip()
                if not line:
                    continue
                if line.startswith("["):
                    in_sec = line.upper().startswith("[MIXING")
                    continue
                if in_sec:
                    parts = line.split()
                    if len(parts) >= 2:
                        models[parts[0]] = parts[1].upper()
    except OSError:
        pass
    return models


class NzingaFlowSolver:
    """
    Vectorized Lagrangian Transport Approach solver voor EPANET-netwerken.

    Kenmerken
    ----------
    Multi-species     C heeft shape (n, n_species); alle stoffen in één operatie.
    Wandreacties      Twee-film-model per leiding; afhankelijk van Re en k_wall.
    Tanks             Massabehoudend CSTR-model (impliciet Euler, stabiel voor grote dt):
                      nemen aankomende segmenten op en geven water als nieuwe
                      segmenten af aan hun uitgaande leidingen.
    EPS               Hydraulica volgt de tijdsimulatie van EPANET (hydraulics='eps'):
                      update_hydraulics(simtime) zet de EPANET-klok door; tanks
                      en controls zoals in EPANET.
    Pompen/afsluiters Elementen zonder lengte in het transport (standaard aan).
    Splitsingen       Segmenten proportioneel opgesplitst naar debiet.
    Auto-resize       SegmentStore verdubbelt capaciteit automatisch.
    Stabiliteitscheck CFL + reactie-dt gecontroleerd bij initialisatie en stap.
    Massabalans       MassBalanceTracker bijgehouden per stap (opt-in).

    Gebruik
    -------
        solver = NzingaFlowSolver(
            "netwerk.inp",
            n_species=2,
            k_wall=np.array([[1e-5, 0.0]] * n_pipes),  # [m/s] per pipe per stof
        )
        solver.inject("R1", C_vector=[1.0, 0.5], volume=0.05)
        for step in range(n_steps):
            node_C = solver.step(dt=5.0, decay_k=[0.001, 0.0])
    """

    def __init__(
        self,
        inp_path: str,
        n_species: int = 1,
        capacity: int = 200_000,
        k_wall: np.ndarray | None = None,
        D_mol: float = 1.3e-9,
        nu: float = 1e-6,
        track_mass: bool = False,
        geochem=None,
        temperature: float | None = None,
        leakage_fraction: float = 0.0,
        wall_mode: str = "two_film",
        include_valves: bool = True,
        skip_short_valves: bool = True,
        cache_links: bool = False,
        reversal_deadband: float = 1e-5,
        auto_reservoir_sources: bool = True,
        include_pumps: bool = True,
        hydraulics: str = "eps",
        stagnant_flow: float | None = None,
    ):
        """
        Parameters
        ----------
        inp_path          : pad naar EPANET .inp bestand
        n_species         : aantal te simuleren stoffen
        capacity          : initiële SegmentStore capaciteit (auto-resize)
        k_wall            : wandreactiesnelheid [m/s]; None = geen wandreacties.
                            shape (n_pipes, n_species) of (n_species,) voor uniform
        D_mol             : moleculaire diffusiviteit bij 20°C [m²/s]
        nu                : kinematische viscositeit [m²/s]
        track_mass        : bijhouden van massabalans via MassBalanceTracker
        geochem           : GeochemSolver instantie; vervangt eerste-orde bulkverval.
                            Vereist: pip install phreeqpython
        temperature       : watertemperatuur [°C]. Activeert Arrhenius/Hayduk-Laudie
                            correctie op D_mol en k_wall (Ea_D≈17 kJ/mol, θ_w=1.047).
                            None = geen temperatuurcorrectie (Rossman 1994-compatibel).
        leakage_fraction  : fractie van leiding-debiet dat lekt (0.0–1.0).
                            Elk segment verlaat per tijdstap proportioneel volume
                            zonder chemicaliënadditie (concentratie onveranderd).
                            Typisch 0.05–0.20 voor NL-distributienetwerken.
        wall_mode         : hoe k_wall wordt geïnterpreteerd:
            'two_film' (standaard) — EPANET-compatibel: k_eff=k_f·k_w/(k_f+k_w).
                Gebruik als k_wall uit EPANET-kalibratie komt.
            'direct' — k_wall is al k_eff: k_vol=k_wall·4/D, geen filmweerstand.
                Gebruik als k_wall al een effectieve waarde is.
        include_valves    : als True (standaard) worden afsluiters (PRV, PSV, TCV,
                            FCV, GPV, PCV) meegenomen in de transporttopologie.
                            Met False stopt het transport bij elke afsluiter: water
                            dat een afsluiter zou passeren komt er niet doorheen.
                            Tot en met 1.3.1 was False de standaard.
        include_pumps     : als True (standaard) gaan pompen mee in de
                            transporttopologie, als element zonder lengte: water
                            gaat er in dezelfde tijdstap doorheen (zie
                            skip_short_valves); een gesloten pomp blokkeert.
                            Met False stopt het transport bij elke pomp (tot en
                            met 1.3.1 het enige gedrag).
        hydraulics        : 'eps' (standaard) of 'snapshot'.
            'eps' — de tijdsimulatie van EPANET: update_hydraulics(t) zet de
                EPANET-klok door tot de hydraulische periode waarin t valt.
                Tankniveaus lopen door en controls schakelen zoals in EPANET.
            'snapshot' — elk tijdstip los als stationaire toestand vanaf de
                begincondities (tankniveaus beginnen steeds opnieuw, tijdcontrols
                schuiven niet mee). Exact zonder tanks en controls; tot en met
                1.3.1 het enige gedrag. Bij tanks of controls volgt een waarschuwing.
        stagnant_flow     : debiet [m³/s] waaronder een link stilstaat (geen
                            transport, geen gewicht in de menging). None =
                            EPANET's waarde (0,005 gpm ≈ 3,15e-7 m³/s); 0 = uit.
        cache_links       : link-objectlijst niet na elke hydraulische oplossing opnieuw
                            opbouwen (zie HydraulicModel).  Zelfde resultaten, sneller
                            bij grote netwerken.  Standaard False.
        auto_reservoir_sources : bool
            Injecteer reservoirs met head > 0 automatisch: bron (CONCEN, uit
            [SOURCES] met patroon) of, zonder bron, de beginkwaliteit; het volume
            is het uitgaande debiet × dt. Reservoirs met head 0 worden overgeslagen.
            Zet op False als je reservoirs zelf via inject() wilt voeden (anders
            dubbele massa).
        skip_short_valves : (alleen met include_valves=True) open afsluiters waarvan
                            de lengte kleiner is dan de afstand die water in één
                            tijdstap aflegt (L < v·dt) worden overgeslagen: een
                            segment passeert ze binnen dezelfde stap, zonder een
                            extra tijdstap te verliezen.  Gesloten afsluiters (status
                            CLOSED of debiet ≈ 0) worden NOOIT overgeslagen en blokkeren.
        """
        from .hydraulics import EPANET_Q_STAGNANT_M3S, HydraulicModel
        from .segments import SegmentStore
        from .stability import MassBalanceTracker

        self._tracker = None
        self._tank_release: list = []
        import warnings as _warnings

        self.tank_mix_models = _read_tank_mix_models(inp_path)
        for _tk, _mdl in self.tank_mix_models.items():
            if _mdl not in ("MIXED", "FIFO", "LIFO"):
                _warnings.warn(
                    f"Tank {_tk!r}: tankmodel {_mdl} in het .inp wordt niet ondersteund; "
                    f"NzingaFlow rekent deze tank als MIXED (CSTR). Resultaten "
                    f"kunnen afwijken van EPANET.",
                    stacklevel=2,
                )
        if hydraulics not in ("eps", "snapshot"):
            raise ValueError(f"hydraulics moet 'eps' of 'snapshot' zijn, niet {hydraulics!r}")
        self.hyd = HydraulicModel(
            inp_path,
            include_valves=include_valves,
            include_pumps=include_pumps,
            cache_links=cache_links,
            reversal_deadband=reversal_deadband,
            mode=hydraulics,
            stagnant_flow=EPANET_Q_STAGNANT_M3S if stagnant_flow is None else stagnant_flow,
        )
        self.hyd.solve()
        if hydraulics == "snapshot":
            _dyn = self.hyd.dynamic_elements()
            if _dyn:
                _warnings.warn(
                    f"hydraulics='snapshot' rekent elk tijdstip los, maar dit netwerk "
                    f"heeft {', '.join(_dyn)}: tankvolumes beginnen dan elke "
                    f"hydraulische stap opnieuw bij het beginniveau en controls "
                    f"schakelen niet op het juiste moment. Gebruik hydraulics='eps'.",
                    stacklevel=2,
                )

        (
            self.pipe_start,
            self.pipe_end,
            self.pipe_length,
            self.pipe_area,
            self.node_count,
            self.pipe_ids,
            self.node_names,
        ) = self.hyd.get_topology()

        n_pipes = len(self.pipe_ids)
        self.n_species = n_species
        self.segments = SegmentStore(capacity, n_species)
        self._D_mol = D_mol
        self._nu = nu
        self._temperature = temperature  # [°C] of None
        self._leakage_fraction = float(leakage_fraction)  # 0.0 = geen lekkage
        if wall_mode not in ("two_film", "direct"):
            raise ValueError(f"wall_mode moet 'two_film' of 'direct' zijn, niet {wall_mode!r}")
        self._wall_mode = wall_mode

        # Naam → index
        self.node_index = {name: i for i, name in enumerate(self.node_names)}
        self.pipe_index = {pid: i for i, pid in enumerate(self.pipe_ids)}

        # Tank-knoopindices (epynet Tank-objecten)
        self._tank_nodes = self._detect_tank_nodes()
        self._tank_V = self._get_tank_volumes()  # (n_tanks,) m³ — gecached
        self._tank_C = np.zeros((len(self._tank_nodes), n_species))  # CSTR toestand
        # Tankmodel per tank uit [MIXING]: MIXED (CSTR, standaard), FIFO of LIFO.
        # FIFO/LIFO-tanks bewaren hun inhoud als parcels [volume, C, oplossingnummer],
        # oudste vooraan (FIFO leegt van voren, LIFO van achteren).
        self._tank_models = [
            self.tank_mix_models.get(n.uid, "MIXED")
            for n in self.hyd.net.tanks
            if n.uid in self.node_index
        ]
        self._tank_parcels: list[deque] = [deque() for _ in self._tank_nodes]
        # Cumulatief volume dat per FIFO/LIFO-tank binnenkomt en vertrekt [m³] (controle/balans)
        self._parcel_in = np.zeros(len(self._tank_nodes))
        self._parcel_out = np.zeros(len(self._tank_nodes))

        # Automatische reservoir- en junctionbronnen (zie network_sources.py)
        self._qual_clock: float = 0.0  # kwaliteitstijd [s], telt mee met elke step()
        self._res_sources: list = []
        self._junc_sources: list = []
        self._warned_auto_res: set[str] = set()
        self._in_auto_inject: bool = False
        if auto_reservoir_sources:
            self._res_sources = self._build_reservoir_sources(n_species)
            self._junc_sources = self._build_junction_sources(n_species)

        # Uitgaande leidingen per knoop (herbouwd na flow-reversal)
        self._node_outpipes: dict[int, list[int]] = defaultdict(list)

        # Cache van in/out leidingen per tank — herbouwd bij update_hydraulics()
        self._tank_in_pipes: list[np.ndarray] = []  # per tank: array van inkomende pipe-indices
        self._tank_out_pipes: list[np.ndarray] = []  # per tank: array van uitgaande pipe-indices

        # Per-knoop exit-routing caches (herbouwd bij update_hydraulics)
        # _node_type[nd]  : 0=eindknoop, 1=doorgaand, >=2=splitsing
        # _node_out0[nd]  : index van eerste (hoogste-debiet) uitgangsleiding
        # Hiermee wordt het dominante pad in _handle_exits volledig vectorized.
        self._node_type: np.ndarray | None = None  # (node_count,) int32
        self._node_out0: np.ndarray | None = None  # (node_count,) int32
        self._node_pass: np.ndarray | None = None  # (node_count,) doorlaatfactor, zie routing-cache
        self._node_mixing: np.ndarray | None = None  # (node_count,) bool, mengende knoop
        # Splitsingen: gevectoriseerd (False) of de oude lus per segment (True,
        # alleen voor vergelijking; PhreeqSolutionMode gebruikt altijd de lus).
        self._split_loop: bool = False
        self._demand_out_mass: np.ndarray | None = None  # massa via verbruik deze stap

        # Externe instroom op knopen met negatieve vraag (EPANET). Concentratie
        # van het ingevoerde water per knoop; standaard 0 (zoals EPANET zonder
        # SOURCE). Zie set_source_quality().
        self._node_demand: np.ndarray | None = None  # (node_count,) m³/s, + = uit
        # Al bij de start: update_hydraulics(0) daarna verandert niets meer (zelfde
        # toestand) en zou de knoopvraag anders pas na de eerste wissel bekend zijn.
        _get_demand0 = getattr(self.hyd, "get_node_demand", None)
        if _get_demand0 is not None:
            self._node_demand = _get_demand0()
        self._ext_C: np.ndarray | None = None  # (node_count, n_species)
        # PhreeqSolutionMode: PHREEQC-oplossingnummer van externe instroom per knoop
        # (zie set_source_solution). Ontbreekt een nummer, dan de achtergrondoplossing.
        self._ext_sol: dict[int, int] = {}
        self._ext_sol_warned: set[int] = set()
        # Persistente knoopconcentratie (laatste aankomst) en aankomstvlag
        self._node_C_hold: np.ndarray | None = None  # (node_count, n_species)
        self._res_init_C: np.ndarray | None = (
            None  # beginkwaliteit per knoop (vast, voor reservoirs)
        )
        self.node_arrived: np.ndarray | None = None  # (node_count,) bool, deze stap
        # Uitlaat-concentratie per leiding (laatst aangekomen), voor knoopmenging
        self._pipe_out_C: np.ndarray | None = None  # (n_pipes, n_species)
        self._arrived_nodes: np.ndarray | None = None
        # Gemengde leidingen (tank-achtig, geen segmenten): masker, concentratie
        # en volume per leiding. Zie set_mixed_pipes().
        self._mixed_mask: np.ndarray | None = None
        self._mixed_C: np.ndarray | None = None  # (n_pipes, n_species)
        self._mixed_V: np.ndarray | None = None  # (n_pipes,) m3

        # Wandreacties
        self._k_wall_ms = None  # (n_pipes, n_species) [m/s], None = geen
        self._k_wall_vol: np.ndarray | None = None  # (n_pipes, n_species) [1/s], berekend bij solve
        if k_wall is not None:
            self._k_wall_ms = self._broadcast_kwall(
                np.asarray(k_wall, dtype=float), n_pipes, n_species
            )

        # Gecombineerde decay-factoren: exp(-(k_bulk + k_wall) * dt)
        # Gecached per (n_pipes, n_species); herbouwd bij nieuwe dt of hydraulica.
        self._combined_exp: np.ndarray | None = None
        self._combined_exp_dt: float = -1.0  # dt waarvoor gecached
        self._combined_exp_k: np.ndarray | None = None  # decay_k waarvoor gecached

        # Hydraulica-cache
        self._flow: np.ndarray | None = None
        self._velocity: np.ndarray | None = None
        self._reversed: np.ndarray | None = None  # (n_pipes,) bool — t.o.v. EPANET-definitie
        # Afsluiters overslaan (zie skip_short_valves)
        self._skip_short_valves = bool(skip_short_valves) and (include_valves or include_pumps)
        self._valve_mask = (
            self.hyd.get_valve_mask() if include_valves else np.zeros(n_pipes, dtype=bool)
        )
        self._pump_mask = (
            self.hyd.get_pump_mask() if include_pumps else np.zeros(n_pipes, dtype=bool)
        )
        # Concentratie van reservoirbronnen op dit moment (EPANET rapporteert die
        # als reservoirkwaliteit); gevuld door _auto_inject_reservoirs().
        self._res_C_now: dict[int, np.ndarray] = {}
        self._valve_closed = np.zeros(n_pipes, dtype=bool)
        self._skip_mask = np.zeros(n_pipes, dtype=bool)
        self._skip_target = np.arange(n_pipes, dtype=np.int32)
        self._skip_time = np.zeros(n_pipes, dtype=np.float64)
        self._skip_pass = np.ones(n_pipes, dtype=np.float64)
        self._skip_dt = -1.0
        # Corrigeer start/end voor de initiële stromingsrichting vóór routing-caches.
        self._apply_flow_reversal()
        self._rebuild_tank_pipe_cache()
        self._rebuild_node_routing_cache()
        self._update_kwall_vol()  # bereken initiële k_wall_vol

        # Massabalans
        self._track_mass = track_mass
        self._tracker = MassBalanceTracker(n_species) if track_mass else None

        # Geochemie (PhreeqPython)
        self._geochem = geochem  # GeochemSolver of None
        if geochem is not None and hasattr(geochem, "register_protected"):
            # Het water in FIFO/LIFO-tanks staat niet in de SegmentStore; zonder deze aanmelding
            # zou garbage_collect() de oplossingen van de tankparcels verwijderen.
            geochem.register_protected(self._tank_parcel_solutions)

        self._step_counter = 0
        self._n_after_merge = 0  # aantal segmenten na de laatste merge (merge_growth)
        self._last_dt: float = 1.0  # bijgehouden per step()-aanroep; gebruikt door booster_inject()

        # ── Pre-allocatie van herbruikbare werkbuffers ────────────────────────
        # Doel: geen heap-allocaties meer in de hot-path (step() per tijdstap).
        # Alle buffers worden aangemaakt op basis van de maximale verwachte grootte;
        # ze worden in-place overschreven zonder nieuwe array-objecten aan te maken.
        nc = self.node_count
        self._buf_node_C = np.zeros((nc, n_species), dtype=np.float64)  # node_mixing uitvoer
        self._buf_node_flow = np.zeros(nc, dtype=np.float64)  # debiet per knoop (geochem)
        self._buf_exit_C = np.zeros(
            (capacity, n_species), dtype=np.float64
        )  # geëxiteerde concentraties
        self._buf_exit_V = np.zeros(capacity, dtype=np.float64)  # geëxiteerde volumes
        self._buf_n_exit = 0  # aantal geldig gevulde rijen in _buf_exit_*
        self._buf_wC = np.zeros(
            (capacity, n_species), dtype=np.float64
        )  # gewogen massa in node_mixing
        self._buf_exit_mask = np.zeros(capacity, dtype=np.bool_)  # exit-detectie resultaat
        # Tank-buffers (klein; n_tanks typisch < 10)
        n_tanks = len(self._tank_nodes)
        self._buf_Q_in = np.zeros(max(n_tanks, 1), dtype=np.float64)
        self._buf_Q_out = np.zeros(max(n_tanks, 1), dtype=np.float64)
        self._buf_C_in = np.zeros((max(n_tanks, 1), n_species), dtype=np.float64)

        # Koppel resize-callback: als SegmentStore zijn capaciteit verdubbelt,
        # schalen de exit-buffers mee zodat ze nooit te klein zijn.
        self.segments.on_resize = self._on_store_resize

    # ── Numba JIT warmup ──────────────────────────────────────────────────────

    def warmup_numba(self) -> None:
        """
        Trigger Numba JIT-compilatie vóór de eerste simulatiestap.

        Roep eenmalig aan na het aanmaken van de solver (~0.5-2 s eenmalig).
        Daarna start elke tijdstap zonder compilatie-overhead.
        Doet niets als Numba niet geïnstalleerd is.
        """
        from .lta import warmup_numba as _warmup
        from .merging import warmup_numba_merging as _warmup_merge

        _warmup(self.n_species)
        _warmup_merge(self.n_species)

    # ── Beginkwaliteit ───────────────────────────────────────────────────────

    def set_initial_quality(
        self,
        node_quality: np.ndarray | dict,
        simtime: int = 0,
        dt: float | None = None,
    ) -> None:
        """
        Initialiseer het netwerk met beginconcentraties per knoop.

        Vult elke leiding met één segment dat de gehele leidinginhoud
        vertegenwoordigt (volume = L × A) en de concentraties van de
        upstream knoop draagt.  Dit simuleert de EPANET-MSX [QUALITY]
        GLOBAL/NODE initialisatie.

        Roep aan vóór EPSRunner.run().  De methode roept intern
        update_hydraulics(simtime) aan zodat de stroomrichting bekend is
        vóór de segmenten worden aangemaakt.

        Parameters
        ----------
        node_quality : ndarray (node_count, n_species)  of  dict
            Beginconcentraties per knoop.
            Als dict: {knoopnaam: ndarray(n_species)} — alle niet-genoemde
            knopen krijgen concentratie 0.
            Als ndarray: directe concentratiematrix, rij-index = node_index.
        simtime : int
            EPANET-simulatietijd [s] voor de hydraulische initialisatie.
            Standaard 0 (beginconditie).
        dt : float, optional
            Kwaliteitstijdstap [s] (zelfde als EPSRunner/step). Elke leiding
            wordt opgedeeld in segmenten van ongeveer v·dt, zodat het
            beginwater met de juiste aankomsttijden de uitgang bereikt (punt 3).
            Zonder dt (en zonder eerdere step) blijft één segment per leiding,
            met een waarschuwing.

        Voorbeelden
        -----------
        # Globale beginconcentraties (EPANET-MSX QUALITY GLOBAL)
        C0 = np.zeros((solver.node_count, solver.n_species))
        C0[:, SP['ALK']] = 0.004
        C0[:, SP['H']]   = 2.818e-8
        solver.set_initial_quality(C0)

        # Mix van globaal en node-specifiek via dict
        C0 = np.zeros((solver.node_count, solver.n_species))
        C0[:, SP['ALK']] = 0.004         # globaal
        solver.set_initial_quality(C0)
        # Daarna node-overschrijvingen via losse inject_pipe aanroepen,
        # of geef ze meteen mee als dict:
        solver.set_initial_quality({
            '__global__': C_global,       # speciale sleutel voor alle knopen
            '4':          C_node4,        # overschrijft knoop '4'
            '5':          C_node5,
        })
        """
        # ── Zet hydraulica op voor simtime ─────────────────────────────────
        self.update_hydraulics(simtime=simtime)
        flow, velocity = self._get_hydraulics()

        # ── Bouw concentratiematrix ─────────────────────────────────────────
        n_sp = self.n_species
        nc = self.node_count

        if isinstance(node_quality, dict):
            C_node = np.zeros((nc, n_sp), dtype=np.float64)
            # '__global__' sleutel vult alle knopen
            if "__global__" in node_quality:
                C_node[:] = np.asarray(node_quality["__global__"], dtype=np.float64)
            # Knoop-specifieke overschrijvingen
            for uid, c_vec in node_quality.items():
                if uid == "__global__":
                    continue
                idx = self.node_index.get(uid)
                if idx is None:
                    raise self._unknown_node(uid, "set_initial_quality: ")
                C_node[idx] = np.asarray(c_vec, dtype=np.float64)
        else:
            C_node = np.asarray(node_quality, dtype=np.float64)
            if C_node.shape != (nc, n_sp):
                raise ValueError(
                    f"set_initial_quality: verwacht shape ({nc}, {n_sp}), gekregen {C_node.shape}"
                )

        # ── Wis eventuele bestaande segmenten ──────────────────────────────
        if self._tracker:
            # Eerder geboekte massa die hier verdwijnt, terugboeken (anders telt
            # een tweede aanroep de beginmassa dubbel).
            self._tracker.record_injection_mass(-self._tracker.current_mass(self.segments))
        self.segments.n = 0

        # Tanks starten met de concentratie van hun knoop.
        if len(self._tank_nodes) > 0:
            C_t_new = C_node[self._tank_nodes].copy()
            if self._tracker and len(self._tank_V) == len(self._tank_nodes):
                self._tracker.record_injection_mass(
                    ((C_t_new - self._tank_C) * self._tank_V[:, np.newaxis]).sum(axis=0)
                )
            self._tank_C[:] = C_t_new
            for ti in range(len(self._tank_nodes)):
                if self._tank_models[ti] in ("FIFO", "LIFO"):
                    self._init_parcel_tank(ti)

        # Persistente knoopconcentratie start met de beginconditie (punt 5):
        # knopen die pas later een aankomst krijgen, tonen tot dan deze waarde.
        self._node_C_hold = C_node.copy()
        # Beginkwaliteit blijft bewaard: een reservoir zonder bron houdt in EPANET
        # altijd deze waarde, ook als het zelf water ontvangt.
        self._res_init_C = C_node.copy()
        # Uitlaatconcentratie per leiding = begininhoud (stroomafwaarts, zie hieronder)
        self._pipe_out_C = C_node[self.pipe_end].copy()

        # ── Vul elke leiding met beginsegmenten van lengte ≈ v·dt ─────────────
        # Het water van de leiding komt op één positie per segment te staan:
        # het segment op x_k = k·ℓ krijgt aankomst na (L − x_k)/v, zoals de
        # echte inhoud. Eén blok op x = 0 kwam als één lading aan.
        dt_seg = dt if dt is not None else getattr(self, "_last_dt", None)
        if dt is None and dt_seg is None:
            import warnings

            warnings.warn(
                "set_initial_quality: geen dt opgegeven; elke leiding krijgt één "
                "beginsegment (aankomsttijd onnauwkeurig). Geef dt= mee.",
                stacklevel=2,
            )
        vel_all = velocity
        n_added = 0
        for pi in range(len(self.pipe_ids)):
            L = float(self.pipe_length[pi])
            A = float(self.pipe_area[pi])
            vol_total = L * A  # totale leidinginhoud [m³]
            # EPANET vult een leiding met de beginkwaliteit van de stroomafwaartse
            # knoop (gecontroleerd op pulse4.inp: leiding R1→J1 = 510 = J1,
            # leiding J10→T1 = 530 = T1), niet van de upstream knoop.
            src_node = int(self.pipe_end[pi])
            v = float(vel_all[pi])
            if dt_seg and dt_seg > 0.0 and v > self._V_EPS:
                # Begrensd: bij (bijna) stilstaand water geeft L/(v·dt) miljarden
                # segmenten (wst.inp: v tot 1e-12). Stilstaand water arriveert
                # binnen de simulatie toch nauwelijks; zie _MAX_INIT_SEGMENTS.
                n_seg = int(min(self._MAX_INIT_SEGMENTS, max(1, np.ceil(L / (v * dt_seg)))))
            else:
                n_seg = 1
            cell = L / n_seg
            vol = vol_total / n_seg
            for k in range(n_seg):
                self.segments.add(
                    pipe=pi,
                    x=k * cell,
                    volume=vol,
                    C_vector=C_node[src_node],
                )
                self._sync_geochem_new_segment()
                n_added += 1
            if self._tracker:
                # Beginmassa boeken als 'injectie'; anders blijft injected = 0 en
                # meldt het rapport (total_in = 0 → fout 0) onterecht 'ok'.
                self._tracker.record_injection(C_node[src_node], vol_total)

        # Invalideer hydraulica-cache (segmenten zijn nieuw)
        self._combined_exp_dt = -1.0
        self._combined_exp_k = None

    # ── Hydraulica ────────────────────────────────────────────────────────────

    def update_hydraulics(self, simtime: int = 0) -> None:
        """
        Herbereken hydraulica voor een EPS-tijdstip [s].

        Detecteert automatisch flow reversals en past pipe_start, pipe_end
        en _node_outpipes aan zodat advectie altijd in de juiste richting loopt.

        Met hydraulics='eps' (standaard) is dit de toestand van EPANET's
        tijdsimulatie in de hydraulische periode waarin simtime valt; een
        aanroep binnen dezelfde periode verandert niets. Zie
        next_hydraulic_change() voor het einde van de periode.
        """
        changed = self.hyd.solve(simtime=simtime)
        # Kwaliteitsklok volgt de hydraulische tijd (patronen van automatische bronnen);
        # binnen een hydraulische stap telt step() er dt bij op.
        self._qual_clock = float(simtime)
        if changed is False:
            # Zelfde hydraulische toestand (zelfde tijdstip, of bij hydraulics='eps'
            # dezelfde EPANET-periode): niets opnieuw opbouwen. Vooral de tankvolumes
            # niet terugzetten: die lopen binnen de periode in het tankmodel door.
            return
        self._flow = None
        self._velocity = None
        # Knoopvraag is optioneel: een hydraulische bron zonder get_node_demand()
        # (bv. een eenvoudige stub of een andere solver) krijgt geen externe
        # instroom. Zo blijft de hydraulische bron verwisselbaar (punt 7).
        _get_demand = getattr(self.hyd, "get_node_demand", None)
        self._node_demand = _get_demand() if _get_demand is not None else None
        # _reversed niet wissen: _apply_flow_reversal() vergelijkt met de
        # vorige masker om segmenten alleen te spiegelen bij échte richtingswissel.
        self._apply_flow_reversal()
        self._update_kwall_vol()
        self._combined_exp_dt = -1.0  # invalideer na hydraulica-update
        self._combined_exp_k = None
        self._skip_dt = -1.0  # skip-cache hangt af van flow/status/dt
        # Tankvolumes kunnen veranderen tijdens EPS (peil varieert)
        if len(self._tank_nodes) > 0:
            new_V = self._get_tank_volumes()
            for ti, mdl in enumerate(self._tank_models):
                if mdl in ("FIFO", "LIFO"):
                    new_V[ti] = self._tank_V[ti]  # volume = som van de parcels
            if self._tracker and len(new_V) == len(self._tank_V):
                # EPANET zet het tankvolume terug op de eigen waarde: dat is water
                # dat met de tankconcentratie bijkomt/verdwijnt → als injectie boeken.
                self._tracker.record_injection_mass(
                    (self._tank_C * (new_V - self._tank_V)[:, np.newaxis]).sum(axis=0)
                )
            self._tank_V = new_V
            self._rebuild_tank_pipe_cache()
        self._rebuild_node_routing_cache()
        # Links zonder lengte (afsluiters, pompen) bevatten geen water: wat er
        # uitkomt is wat de bovenstroomse knoop nu heeft. Zonder dit gebruikt de
        # knoopmenging na een richtingswissel of het aanslaan van een pomp de
        # oude uitlaatwaarde (bv. de beginkwaliteit) tot er water doorheen gaat.
        if self._pipe_out_C is not None and self._node_C_hold is not None:
            zl = self.pipe_length <= 0.0
            if zl.any():
                self._pipe_out_C[zl] = self._node_C_hold[self.pipe_start[zl]]

    def next_hydraulic_change(self) -> float | None:
        """
        Tijdstip [s] waarop de hydraulica opnieuw moet worden bijgewerkt: het
        einde van de huidige EPANET-periode (hydraulics='eps'). EPANET voegt
        zelf extra momenten in als een tank vol of leeg raakt of een control
        schakelt. None bij hydraulics='snapshot' of aan het einde.
        EPSRunner gebruikt dit naast hyd_dt.
        """
        period = getattr(self.hyd, "period", None)
        if period is None:
            return None
        end = period()[1]
        return None if end is None else float(end)

    def _combined_exp_needs_rebuild(self, dt: float, decay_k: np.ndarray) -> bool:
        """
        True als de gecachede combined_exp niet meer geldt voor (dt, decay_k).

        Vergelijkt decay_k exact (np.array_equal). Niet np.allclose: de
        standaard atol=1e-8 is in 1/s zo groot (≈ 0,001/dag) dat een
        verandering van bijv. [0.0] naar [5e-9] als "gelijk" gold en het
        nieuwe verval stilzwijgend genegeerd werd.
        """
        return (
            self._combined_exp is None
            or self._combined_exp_dt != dt
            or self._combined_exp_k is None
            or self._combined_exp_k.shape != decay_k.shape
            or not np.array_equal(self._combined_exp_k, decay_k)
        )

    def _apply_flow_reversal(self) -> None:
        """
        Pas pipe_start, pipe_end en _node_outpipes aan op basis van de
        actuele stromingsrichting. Wordt aangeroepen na elke hydraulica-update.

        Leidingen waarvan EPANET een negatief debiet rapporteert stromen
        feitelijk in omgekeerde richting. We wisselen pipe_start/pipe_end om
        zodat de LTA-advectie (x loopt van 0 naar pipe_length) altijd klopt.

        Segmentposities worden alleen gespiegeld voor leidingen waarvan de
        stromingsrichting *sinds de vorige aanroep* is omgedraaid. Spiegelen
        op de actuele reversed-masker zou x bij elke hydraulica-update
        opnieuw omklappen zolang het debiet negatief blijft, en zou x niet
        terugzetten wanneer de stroom weer de definitierichting op gaat.
        """
        _, _, reversed_mask = self.hyd.get_hydraulic_state()
        prev_mask = self._reversed

        if not reversed_mask.any():
            # Geen reversals: zorg dat topologie terug op EPANET-waarden staat
            (
                self.pipe_start,
                self.pipe_end,
                self.pipe_length,
                self.pipe_area,
                self.node_count,
                self.pipe_ids,
                self.node_names,
            ) = self.hyd.get_topology()
        else:
            (
                self.pipe_start,
                self.pipe_end,
                self.pipe_length,
                self.pipe_area,
                self.node_count,
                self.pipe_ids,
                self.node_names,
            ) = self.hyd.get_topology_with_reversal()

        # Herbereken uitgaande leidingen per knoop
        self._node_outpipes.clear()
        for p, s in enumerate(self.pipe_start):
            self._node_outpipes[int(s)].append(p)

        # Spiegelen: x_new = L - x_old, alleen bij échte richtingswissel.
        n = self.segments.n
        if n > 0:
            if prev_mask is None:
                prev_mask = np.zeros_like(reversed_mask)
            changed = prev_mask != reversed_mask
            if changed.any():
                seg_pipe = self.segments.pipe[:n]
                chg_pipes = np.where(changed)[0]
                in_chg = np.isin(seg_pipe, chg_pipes)
                if in_chg.any():
                    L_seg = self.pipe_length[seg_pipe[in_chg]]
                    self.segments.x[:n][in_chg] = L_seg - self.segments.x[:n][in_chg]
                    np.clip(self.segments.x[:n], 0.0, None, out=self.segments.x[:n])
                    # Uitlaatconcentratie van omgekeerde leidingen opnieuw bepalen:
                    # na de omkering is het water dat nu naar de knoop stroomt het
                    # water dat het dichtst bij het nieuwe uiteinde staat. Zonder
                    # dit gebruikt de knoopmenging een verouderde waarde (één
                    # stap fout bij elke omkering).
                    if self._pipe_out_C is not None:
                        for p in chg_pipes:
                            ip = np.where(in_chg & (seg_pipe == p))[0]
                            if ip.size:
                                j = ip[np.argmax(self.segments.x[ip])]
                                self._pipe_out_C[p] = self.segments.C[j]

        self._reversed = reversed_mask.copy()

    def _unknown_node(self, node_uid, prefix: str = "") -> KeyError:
        """KeyError voor een onbekende knoopnaam, met de dichtstbijzijnde namen."""
        import difflib

        names = list(getattr(self, "node_names", []) or [])
        strs = [str(n) for n in names]
        same_case = [n for n in strs if n.lower() == str(node_uid).lower()]
        close = same_case + [
            c
            for c in difflib.get_close_matches(str(node_uid), strs, n=3, cutoff=0.5)
            if c not in same_case
        ]
        close = close[:3]
        hint = f" Bedoelde je: {', '.join(repr(c) for c in close)}?" if close else ""
        return KeyError(f"{prefix}onbekende knoopnaam {node_uid!r}.{hint}")

    def _get_hydraulics(self) -> tuple:
        if self._flow is None:
            self._flow, self._velocity, self._reversed = self.hyd.get_hydraulic_state()
        return self._flow, self._velocity

    def _update_kwall_vol(self) -> None:
        """
        Herbereken k_wall_vol [1/s] na elke hydraulica-update.

        wall_mode='two_film'  (standaard, EPANET-compatibel):
            Twee-film serieweerstand: k_eff = k_f·k_w/(k_f+k_w)
            k_f afhankelijk van Re via Sherwood-correlatie.
            Gebruik als k_wall afkomstig is uit EPANET-kalibratie —
            EPANET past intern hetzelfde model toe bij orde-1 wandreacties.

        wall_mode='direct':
            k_wall direct als k_eff: k_vol=k_wall·4/D, geen filmweerstand.
            Gebruik als k_wall al een effectieve waarde is (bijv. teruggerekend
            zonder twee-film model). Voorkomt dubbele filmweerstand.
        """
        if self._k_wall_ms is None:
            self._k_wall_vol = None
            return

        diam = np.sqrt(4 * self.pipe_area / np.pi)  # m
        # Links zonder lengte (afsluiters, pompen) hebben geen wand; een pomp heeft
        # ook diameter 0, wat 4/D = oneindig zou geven (en alle massa vernietigen).
        no_wall = (self.pipe_length <= 0.0) | (diam <= 0.0)
        diam = np.where(diam > 0.0, diam, 1.0)

        if self._wall_mode == "direct":
            # k_wall is al k_eff — geen filmweerstand berekenen.
            # Optioneel: temperatuurcorrectie θ_w=1.047 (Rossman 2000).
            k_w = np.asarray(self._k_wall_ms, dtype=np.float64).copy()
            if self._temperature is not None:
                k_w *= 1.047 ** (self._temperature - 20.0)
            self._k_wall_vol = k_w * (4.0 / diam[:, np.newaxis])
            self._k_wall_vol[no_wall] = 0.0
            return

        # two_film (standaard): serieweerstand film + wandreactie
        from .lta import compute_wall_k

        _, vel = self._get_hydraulics()
        self._k_wall_vol = compute_wall_k(
            diam,
            vel,
            self._k_wall_ms,
            D_mol=self._D_mol,
            nu=self._nu,
            pipe_length=self.pipe_length,
            temperature=self._temperature,
        )
        self._k_wall_vol[no_wall] = 0.0

    # ── Tijdstap-stabiliteitscontrole ─────────────────────────────────────────

    def check_stability(self, dt: float, decay_k, warn: bool = True) -> dict:
        """
        Controleer CFL en reactie-stabiliteit voor de opgegeven tijdstap.

        Returns een rapport-dict; zie stability.check_dt() voor inhoud.

        Een CFL-overschrijding (dt > L/v in de kortste leiding) is voor deze solver
        geen instabiliteit: een segment doorloopt korte leidingen binnen één stap
        (cascade, met de resterende reistijd). Er volgt daarom alleen een
        waarschuwing als er wandreacties zijn: het wandverval van een stap wordt
        toegerekend aan de leiding waar het segment aan het begin van de stap is,
        dus korte leidingen die het binnen de stap doorloopt tellen niet mee. Een
        te grote stap voor de reactiesnelheid geeft wel altijd een waarschuwing.
        """
        import warnings

        from .stability import check_dt

        _, vel = self._get_hydraulics()
        report = check_dt(
            dt,
            self.pipe_length,
            vel,
            np.asarray(decay_k, dtype=float),
            self._k_wall_vol,
            warn=False,
        )
        if warn:
            for v in report["violations"]:
                if v.startswith("CFL"):
                    kw = self._k_wall_vol
                    if kw is None or not np.any(kw > 0.0):
                        continue
                    v = (
                        v + "; met wandreacties tellen korte leidingen die een segment "
                        "binnen één stap doorloopt niet mee voor het wandverval"
                    )
                warnings.warn(f"Tijdstap instabiliteit: {v}", RuntimeWarning, stacklevel=2)
        return report

    def recommended_dt(self, decay_k) -> float:
        """Geeft de aanbevolen tijdstap terug op basis van CFL en reactie."""
        from .stability import recommended_dt

        _, vel = self._get_hydraulics()
        return recommended_dt(
            self.pipe_length,
            vel,
            np.asarray(decay_k, dtype=float),
            self._k_wall_vol,
        )

    # ── Injectie ──────────────────────────────────────────────────────────────

    def _build_reservoir_sources(self, n_species: int) -> list:
        """Lijst (naam, knoopindex, sterkte, patroonwaarden, patroonstap, patroonstart)."""
        from .network_sources import pattern_timing, pattern_values, reservoir_sources

        net = self.hyd.net
        found: list = []
        pstep, pstart = pattern_timing(net)
        for r in reservoir_sources(net):
            if r.name not in self.node_index:
                continue
            if r.kind is not None and r.kind != "CONCEN":
                raise NotImplementedError(
                    f"Reservoir '{r.name}': bronsoort {r.kind} wordt niet automatisch "
                    f"ondersteund. Gebruik auto_reservoir_sources=False en injecteer "
                    f"zelf met inject()."
                )
            if r.kind == "CONCEN" and n_species != 1:
                raise NotImplementedError(
                    f"Reservoir '{r.name}' heeft een CONCEN-bron; automatische "
                    f"reservoirbronnen werken alleen met n_species=1. Gebruik "
                    f"auto_reservoir_sources=False."
                )
            values: list = pattern_values(net, r.pattern) if r.pattern is not None else []
            found.append((r.name, self.node_index[r.name], r.strength, values, pstep, pstart))
        return found

    def _build_junction_sources(self, n_species: int) -> list:
        """Bronnen op junctions (negatieve vraag = instroom). Zelfde tuple-vorm als reservoirs."""
        from .network_sources import junction_sources, pattern_timing, pattern_values

        net = self.hyd.net
        found: list = []
        pstep, pstart = pattern_timing(net)
        for r in junction_sources(net):
            if r.name not in self.node_index:
                continue
            if r.kind != "CONCEN":
                import warnings

                warnings.warn(
                    f"Knoop '{r.name}': bronsoort {r.kind} op een junction wordt niet "
                    f"automatisch toegepast (alleen CONCEN). Gebruik set_source_quality().",
                    UserWarning,
                    stacklevel=3,
                )
                continue
            if n_species != 1:
                raise NotImplementedError(
                    f"Knoop '{r.name}' heeft een CONCEN-bron; automatische bronnen werken "
                    f"alleen met n_species=1. Gebruik auto_reservoir_sources=False."
                )
            values: list = pattern_values(net, r.pattern) if r.pattern is not None else []
            found.append((r.name, self.node_index[r.name], r.strength, values, pstep, pstart))
        return found

    def _apply_junction_sources(self, t: float) -> None:
        """Stel de instroomconcentratie in van junctions met bron en negatieve vraag."""
        if not self._junc_sources or self._node_demand is None:
            return
        from .network_sources import pattern_multiplier

        for name, ni, strength, values, pstep, pstart in self._junc_sources:
            if self._node_demand[ni] < 0.0:
                c = strength * pattern_multiplier(values, t, pstep, pstart)
                self.set_source_quality(name, np.array([c]))

    def _auto_inject_reservoirs(self, dt: float) -> None:
        """Voed actieve reservoirs met hun bron; wordt aan het begin van elke step() aangeroepen."""
        t = self._qual_clock
        self._qual_clock += float(dt)
        self._apply_junction_sources(t)
        if not self._res_sources:
            return
        from .network_sources import pattern_multiplier

        flow, _ = self._get_hydraulics()
        for name, ni, strength, values, pstep, pstart in self._res_sources:
            if strength is None:
                # Geen bron: vaste beginkwaliteit van het reservoir (zoals EPANET)
                c = (
                    self._res_init_C[ni].copy()
                    if self._res_init_C is not None
                    else np.zeros(self.n_species)
                )
            else:
                c = np.array([strength * pattern_multiplier(values, t, pstep, pstart)])
                self._res_C_now[ni] = c
            vol = float(flow[self.pipe_start == ni].sum()) * float(dt)
            if vol <= 0.0:
                continue
            self._in_auto_inject = True
            try:
                self.inject(name, c, vol)
            finally:
                self._in_auto_inject = False

    def inject(self, node_uid: str, C_vector, volume: float) -> None:
        """
        Injecteer vanuit een knoop proportioneel over alle uitgaande leidingen.

        Het opgegeven volume wordt verdeeld naar rato van het debiet per leiding,
        zodat de massa-injectie overeenkomt met de werkelijke stroomverdeling.
        Bij slechts één uitgaande leiding gaat het volledige volume daarheen.

        Parameters
        ----------
        node_uid : EPANET knoopnaam (bijv. 'R1', 'J1')
        C_vector : concentraties per stof, lengte n_species
        volume   : totaal segmentvolume [m³]
        """
        node_idx = self.node_index.get(node_uid)
        if node_idx is None:
            raise self._unknown_node(node_uid)
        if (
            not self._in_auto_inject
            and any(src[1] == node_idx for src in self._res_sources)
            and node_uid not in self._warned_auto_res
        ):
            self._warned_auto_res.add(node_uid)
            import warnings

            warnings.warn(
                f"Reservoir '{node_uid}' wordt automatisch gevoed "
                f"(auto_reservoir_sources=True). Deze inject() voegt daar extra "
                f"water toe. Verwijder de handmatige injectie of zet "
                f"auto_reservoir_sources=False.",
                UserWarning,
                stacklevel=2,
            )
        out = self._node_outpipes.get(node_idx, [])
        if not out:
            # Geen uitgaande leidingen op dit tijdstip (eindknoop of flow
            # reversal): booster-injectie stilt overgeslagen, geen fout.
            # Dit is consistent met EPANET-MSX gedrag bij Q_out = 0.
            return
        flow, _ = self._get_hydraulics()
        C_arr = np.asarray(C_vector, dtype=np.float64)

        if len(out) == 1:
            self.segments.add(pipe=out[0], x=0.0, volume=volume, C_vector=C_arr)
            self._sync_geochem_new_segment()
            if self._tracker:
                self._tracker.record_injection(C_arr, volume)
        else:
            # Verdeel volume proportioneel over uitgaande leidingen
            flows = np.array([flow[p] for p in out], dtype=np.float64)
            tot_q = flows.sum()
            if tot_q <= 0:
                # Geen debiet: injecteer in eerste leiding als fallback
                self.segments.add(pipe=out[0], x=0.0, volume=volume, C_vector=C_arr)
                self._sync_geochem_new_segment()
                if self._tracker:
                    self._tracker.record_injection(C_arr, volume)
                return
            for p, q in zip(out, flows):
                vol_p = volume * q / tot_q
                if vol_p > 0:
                    self.segments.add(pipe=p, x=0.0, volume=vol_p, C_vector=C_arr)
                    self._sync_geochem_new_segment()
            if self._tracker:
                self._tracker.record_injection(C_arr, volume)

    def inject_pipe(self, pipe_uid: str, C_vector, volume: float, x: float = 0.0) -> None:
        """Injecteer direct in een leiding op positie x [m]."""
        pipe_idx = self.pipe_index[pipe_uid]
        C_arr = np.asarray(C_vector, dtype=np.float64)
        self.segments.add(pipe=pipe_idx, x=x, volume=volume, C_vector=C_arr)
        self._sync_geochem_new_segment()
        if self._tracker:
            self._tracker.record_injection(C_arr, volume)

    def _sync_geochem_new_segment(self, sol_num: int | None = None) -> None:
        """
        Koppel het laatst toegevoegde segment aan een oplossingnummer voor
        oplossingnummer-gebaseerde geochemie-modi (bijv. PhreeqSolutionMode).

        inject()/inject_pipe()/booster_inject() werken met een C_vector; die
        wordt door PhreeqSolutionMode genegeerd (het gebruikt geen C-matrix).
        Zonder deze koppeling zou ``sol_ids`` op de nieuwe index een
        verweesd of hergebruikt oplossingnummer bevatten na een eerdere
        remove()/add(). Standaard wordt de achtergrondoplossing gebruikt —
        de geïnjecteerde concentratie wordt dan NIET chemisch gerepresenteerd.
        Voor scheikundig correcte injecties: maak zelf een PHREEQC-oplossing
        aan en geef het nummer door via ``sol_num``, of roep na deze aanroep
        ``self._geochem.on_segment_added(self.segments.n - 1, sol_num)`` aan.
        """
        if self._geochem is not None and hasattr(self._geochem, "sol_ids"):
            self._geochem.on_segment_added(self.segments.n - 1, sol_num)

    def booster_inject(
        self,
        node_uid: str,
        C_set: np.ndarray | list,
        flow_frac: float = 1.0,
    ) -> None:
        """
        Booster-injectie op een knoop: stel de concentratie in op een vaste
        waarde voor alle uitgaande leidingen (zoals een chloor-boosterstation).

        In tegenstelling tot inject() wordt hier geen nieuw segment aangemaakt
        op basis van een extern volume. In plaats daarvan worden de concentraties
        van bestaande segmenten aan het begin (x=0) van de uitgaande leidingen
        van de knoop overschreven.

        Als er nog geen segment aan het begin van een uitgaande leiding staat,
        wordt er één aangemaakt met een volume gelijk aan flow × qual_dt.
        Gebruik inject() als je liever een volume-gebaseerde injectie wilt.

        Parameters
        ----------
        node_uid  : EPANET knoopnaam (bijv. 'B1', 'J5')
        C_set     : (n_species,) doelconcentratie per stof [mg/L of dimensieloos]
                    Stoffen met C_set[s] < 0 worden niet gewijzigd.
        flow_frac : fractie van de uitgaande debieten waarop de booster werkt
                    (default 1.0 = alle uitgaande leidingen)

        Raises
        ------
        KeyError   : als node_uid niet bestaat
        ValueError : als de knoop geen uitgaande leidingen heeft
        """
        node_idx = self.node_index.get(node_uid)
        if node_idx is None:
            raise self._unknown_node(node_uid)

        out = self._node_outpipes.get(node_idx, [])
        if not out:
            # Geen uitgaande leidingen op dit tijdstip (eindknoop of flow
            # reversal): booster-injectie stilt overgeslagen, geen fout.
            # Dit is consistent met EPANET-MSX gedrag bij Q_out = 0.
            return

        flow, _ = self._get_hydraulics()
        C_set = np.asarray(C_set, dtype=np.float64)
        active = C_set >= 0  # stoffen die we wél instellen

        # Selecteer de leidingen met het hoogste debiet (flow_frac)
        if flow_frac < 1.0:
            sorted_out = sorted(out, key=lambda p: -flow[p])
            cum = 0.0
            tot = sum(flow[p] for p in out)
            selected = []
            for p in sorted_out:
                selected.append(p)
                cum += flow[p]
                if cum >= flow_frac * tot:
                    break
        else:
            selected = out

        n = self.segments.n
        for pipe_idx in selected:
            # Zoek bestaand segment aan begin (x < kleine drempel)
            threshold = self.pipe_length[pipe_idx] * 0.01
            if n > 0:
                at_start = (self.segments.pipe[:n] == pipe_idx) & (self.segments.x[:n] < threshold)
                if at_start.any():
                    # Overschrijf concentraties voor actieve stoffen.
                    # Let op: dubbele fancy indexing (C[:n][mask]) levert een
                    # kopie op — schrijf daarom via expliciete integer-indices.
                    rows = np.where(at_start)[0]
                    cols = np.where(active)[0]
                    if self._tracker:
                        # Massa-wijziging door het overschrijven boeken als injectie
                        # (kan negatief zijn), anders klopt de massabalans niet.
                        old_C = self.segments.C[np.ix_(rows, cols)]
                        vol_r = self.segments.volume[rows][:, np.newaxis]
                        dm = np.zeros(self.n_species, dtype=np.float64)
                        dm[cols] = ((C_set[active] - old_C) * vol_r).sum(axis=0)
                        self._tracker.record_injection_mass(dm)
                    self.segments.C[np.ix_(rows, cols)] = C_set[active]
                    continue

            # Geen bestaand segment: maak nieuw segment aan.
            # Volume = flow [m³/s] × tijdstap [s] → correcte eenheid [m³].
            # _last_dt wordt bijgehouden door step(); vóór de eerste step()-aanroep
            # is _last_dt=1.0 (conservatieve standaard).
            vol = max(flow[pipe_idx] * self._last_dt, 1e-9)
            C_new = np.zeros(self.n_species, dtype=np.float64)
            C_new[active] = C_set[active]
            self.segments.add(pipe=pipe_idx, x=0.0, volume=vol, C_vector=C_new)
            self._sync_geochem_new_segment()
            if self._tracker:
                self._tracker.record_injection(C_new, vol)

    # ── Tijdstap ──────────────────────────────────────────────────────────────

    def step(
        self,
        dt: float,
        decay_k,
        merge_interval: int = 10,
        merge_tol: float = 1e-6,
        check_cfl: bool = False,
        merge_span: float | None = 1.0,
        merge_rel_tol: float = 0.0,
        merge_growth: float | None = 2.0,
    ) -> np.ndarray:
        """
        Voer één kwaliteitstijdstap uit.

        Volgorde
        --------
        1. CFL-check (optioneel)
        2. Bulk + wandverval (in-place)
        3. Advectie (in-place)
        4. Exit-detectie
        5. Knoopmenging → node_C
        5b. Geochemisch evenwicht na menging (alleen bij geochem ≠ None)
        6. Tank-update (massabehoudend CSTR; instroom = aangekomen segmenten)
        7. Pipe-overgang / splitsing / eindknoop-verwijdering
           (overshoot voorbij het leidingeinde gaat als tijd mee)
        7b. Tankafgifte: tankwater gaat als nieuwe segmenten (x = 0) de
            uitgaande leidingen in
        8. Segment merging (elke merge_interval stappen)
        9. Massabalans registreren (indien track_mass=True)

        Parameters
        ----------
        dt             : tijdstap [s]
        decay_k        : (n_species,) bulkvervalconstanten [1/s]
        merge_interval : voer merging uit elke N stappen
        merge_tol      : concentratietolerantie voor merging
        merge_rel_tol  : relatieve concentratietolerantie voor merging (0 = uit)
        check_cfl      : als True, controleer CFL en waarschuw indien nodig
        merge_span     : samenvoegen alleen als de span van het paar blijft
                         onder merge_span·v·dt. None of 0 schakelt de
                         positie-voorwaarde niet in (oud, niet aanbevolen).
        merge_growth   : ook samenvoegen (los van merge_interval) zodra het aantal
                         segmenten sinds de laatste merge met deze factor is gegroeid.
                         Bij een fijnmazig net verdubbelt elke splitsing het aantal
                         segmenten; zonder deze grens liep het op een grid van 4.900
                         knopen in 10 stappen op tot 1,7 miljoen. None = uit.

        Returns
        -------
        node_C : (node_count, n_species)
            Persistente knoopconcentratie: bij een aankomst de (gemengde)
            aankomstconcentratie, anders de laatst bekende waarde. Zie
            ``node_arrived`` voor de aankomstvlag van deze stap.
        """
        from .lta import (
            advect,
            build_combined_exp,
            combined_decay_multi,
            exit_detect,
        )
        from .merging import merge_segments

        flow, velocity = self._get_hydraulics()
        decay_k = np.asarray(decay_k, dtype=np.float64)
        if self._mixed_mask is not None:
            self._mixed_prepare()  # vóór alle index-gebruik: segmenten kunnen verdwijnen
        n = self.segments.n
        self._last_dt = float(dt)  # bewaar voor gebruik in booster_inject()

        if check_cfl:
            self.check_stability(dt, decay_k, warn=True)
        self._auto_inject_reservoirs(dt)
        n = self.segments.n

        # Zonder segmenten én zonder tanks valt er niets te doen. Mét tanks moet
        # de stap doorlopen: een tank kan een leeg net opnieuw vullen.
        if n == 0 and len(self._tank_nodes) == 0 and not self._has_external_inflow():
            return self._report_nodes(
                np.zeros((self.node_count, self.n_species), dtype=np.float64),
                np.zeros(self.node_count, dtype=np.float64),
            )

        # 1+2. Bulk + wandverval gecombineerd in één pass
        # combined_exp[p,s] = exp(-(k_bulk[s] + k_wall[p,s]) * dt)
        # Gecached; alleen herbouwd als dt of hydraulica verandert.
        # Massa vóór verval (incl. tussentijdse injecties) voor exacte boekhouding.
        if self._tracker:
            _mass_pre = self.segments.C[:n] * self.segments.volume[:n, np.newaxis]

        if self._geochem is not None:
            pipe_diam = np.sqrt(4 * self.pipe_area / np.pi)
            # Links zonder lengte (afsluiters, pompen) hebben geen wand: oneindige
            # diameter geeft wandoppervlak/volume 0 (een pomp heeft diameter 0, wat
            # in MsxReactionSystem 4/1e-6 m⁻¹ zou geven).
            pipe_diam = np.where(self.pipe_length <= 0.0, np.inf, pipe_diam)
            _, velocity = self._get_hydraulics()
            self._geochem.apply_geochemistry(
                self.segments,
                dt,
                pipe_diam=pipe_diam,
                pipe_vel=velocity,
            )
        else:
            if self._combined_exp_needs_rebuild(dt, decay_k):
                self._combined_exp = build_combined_exp(
                    decay_k, self._k_wall_vol, dt, len(self.pipe_ids)
                )
                self._combined_exp_dt = dt
                self._combined_exp_k = decay_k.copy()
            combined_decay_multi(
                self.segments.C,
                self.segments.pipe,
                self._combined_exp,
                n=n,
            )

        decay_loss = None
        if self._tracker:
            loss_seg = _mass_pre - self.segments.C[:n] * self.segments.volume[:n, np.newaxis]
            if self._geochem is not None:
                # Netto-verandering door geochemie: alles onder 'bulk' boeken.
                decay_loss = (loss_seg.sum(axis=0), np.zeros(self.n_species))
            else:
                kw = (
                    self._k_wall_vol[self.segments.pipe[:n]]
                    if self._k_wall_vol is not None
                    else 0.0
                )
                k_tot = decay_k[np.newaxis, :] + kw
                with np.errstate(divide="ignore", invalid="ignore"):
                    share_b = np.where(k_tot > 0.0, decay_k[np.newaxis, :] / k_tot, 0.0)
                bulk = (loss_seg * share_b).sum(axis=0)
                decay_loss = (bulk, loss_seg.sum(axis=0) - bulk)

        # 3. Advectie
        advect(self.segments.x, self.segments.pipe, velocity, dt, n=n)

        # 3b. Lekkage: proportioneel volume-verlies per segment
        # Elk segment verlaat een fractie _leakage_fraction van zijn volume
        # per tijdstap, overeenkomend met het debietverlies door emitters/lekkage.
        # De concentratie blijft constant (geconserveerd mengmodel): het segment
        # krimpt, maar er stroomt geen extern water in. Bij zuigslag (negatief
        # druk) zou concentratie stijgen — dat is buiten het bereik van dit model.
        if self._leakage_fraction > 0.0:
            # Effectieve lekfractie per tijdstap: f_lek = Q_lek/Q * dt/T_verblijf
            # Benadering: proportioneel aan verblijftijd in het segment
            # volume_nieuw = volume_oud * exp(-lambda_lek * dt)
            # lambda_lek = leakage_fraction / verblijftijd_leiding
            # verblijftijd ≈ pipe_length[pipe] / velocity[pipe]
            safe_vel = np.maximum(velocity[self.segments.pipe[:n]], 1e-6)
            t_verblijf = self.pipe_length[self.segments.pipe[:n]] / safe_vel
            lam_lek = self._leakage_fraction / np.maximum(t_verblijf, 1.0)
            if self._tracker:
                _v_old = self.segments.volume[:n].copy()
            self.segments.volume[:n] *= np.exp(-lam_lek * dt)
            if self._tracker:
                dV = _v_old - self.segments.volume[:n]
                self._tracker.record_leakage((self.segments.C[:n] * dV[:, np.newaxis]).sum(axis=0))

        self._ensure_skip_cache(dt)

        # 4. Exit-detectie — in-place in pre-allocated buffer
        exit_detect(
            self.segments.x,
            self.segments.pipe,
            self.pipe_length,
            self._buf_exit_mask,
            n=n,
        )
        exit_mask = self._buf_exit_mask
        # Stilstaande links (gesloten afsluiter, dode tak) laten niets door:
        # zonder dit verlaat een segment een lengte-0 element (x=0 >= L=0)
        # óók als het gesloten is.
        exit_mask[:n] &= velocity[self.segments.pipe[:n]] > self._V_EPS

        # 5. Knoopmenging: volumegewogen (zie _mix_nodes) met externe instroom.
        #    Een knoop met meerdere bronnen (of externe instroom) geeft het
        #    uitgaande water één gemengde concentratie; een doorgaande knoop
        #    met één bron houdt de Lagrangiaanse segmentconcentraties.
        ext_V = self._external_volume(dt)
        node_C, node_V_tot, mixed_nodes = self._mix_nodes(
            exit_mask,
            n,
            ext_V,
            flow,
            dt,
        )
        if self._mixed_mask is not None:
            self._mixed_update(flow, node_C, dt)
        if self._geochem is None:
            self._apply_mixed_outflow(exit_mask, n, node_C, mixed_nodes)

        # 5b. Geochemisch evenwicht na knoopmenging (alleen bij GeochemSolver).
        #
        # Lineaire concentratiemenging (stap 5) is exact voor conservatieve
        # stoffen maar een benadering voor pH en het koolzuursysteem: het
        # mengsel van twee waters is pas in evenwicht na PHREEQC-berekening.
        # apply_mixing() corrigeert dit in-place voor knopen met debiet > 0,
        # analoog aan Victoria's pp.mix_solutions() bij elke uitvraag.
        if self._geochem is not None:
            # Totaal inkomend debiet per knoop — gebruik pre-allocated buffer
            node_flow = self._buf_node_flow
            node_flow[:] = 0.0
            np.add.at(node_flow, self.pipe_end, np.abs(flow))

            if hasattr(self._geochem, "sol_ids"):
                # PhreeqSolutionMode (of vergelijkbare oplossingnummer-modus):
                # apply_mixing() doet NIETS zonder node_inflows (zie docstring
                # PhreeqSolutionMode.apply_mixing) — die moeten we hier zelf
                # opbouwen uit de PHREEQC-oplossingnummers van de segmenten
                # die deze stap een knoop bereiken.
                node_inflows = self._build_node_inflows(exit_mask, flow, n, ext_V=ext_V, dt=dt)
                self._geochem.apply_mixing(
                    node_C,
                    node_flow,
                    dt,
                    node_inflows=node_inflows,
                )
            else:
                self._geochem.apply_mixing(node_C, node_flow, dt)

        # 6. Tank-update
        if len(self._tank_nodes) > 0:
            node_C = self._update_tanks(node_C, flow, decay_k, dt, exit_mask=exit_mask, n=n)

        # 7. Pipe-overgang
        exited_C, exited_V = self._handle_exits(exit_mask, flow)

        # 7a. Externe instroom verlaat de knoop als nieuwe segmenten (x = 0)
        #     in de uitgaande leidingen, met de gemengde knoopconcentratie.
        self._release_external(flow, ext_V, node_C)

        # 7b. Tanks geven water af aan hun uitgaande leidingen
        self._release_tanks(flow, dt)

        # 8. Merging — alleen als het samengevoegde segment kort genoeg blijft:
        #    span ≤ merge_span·v·dt (punt 2). Zo blijft de aankomsttijd binnen
        #    ~één tijdstap van de werkelijke.
        self._step_counter += 1
        merge_due = self._step_counter % merge_interval == 0
        if not merge_due and merge_growth is not None and merge_growth > 0.0:
            merge_due = self.segments.n > merge_growth * max(self._n_after_merge, 1000)
        if merge_due:
            if self._geochem is not None and hasattr(self._geochem, "sol_ids"):
                # merge_segments() herschikt/compacteert store-rijen volledig
                # (lexsort + reductie) zonder enige sol_ids-remap-hook. Voor
                # een oplossingnummer-modus zoals PhreeqSolutionMode zou dit
                # sol_ids stilzwijgend aan de verkeerde segmenten koppelen.
                # Overslaan tot merge_segments zelf een parallelle-array-hook
                # krijgt.
                pass
            else:
                span = None
                if merge_span is not None and merge_span > 0.0:
                    span = merge_span * velocity * dt
                merge_segments(
                    self.segments,
                    tol=merge_tol,
                    n_pipes=len(self.pipe_ids),
                    max_span=span,
                    rel_tol=merge_rel_tol,
                )
            self._n_after_merge = self.segments.n

        # 9. Massabalans
        if self._tracker:
            if self._demand_out_mass is not None:
                self._tracker.record_outflow_mass(self._demand_out_mass)
                self._demand_out_mass = None
            self._tracker.record_step(
                self.segments,
                decay_k,
                dt,
                self._k_wall_vol,
                exited_C,
                exited_V,
                decay_loss=decay_loss,
            )

        return self._report_nodes(node_C, node_V_tot)

    # ── Massabalansrapport ────────────────────────────────────────────────────

    def mass_balance(self) -> dict | None:
        """
        Geeft het massabalansrapport terug (alleen als track_mass=True).
        """
        if not self._tracker:
            return None
        tank_mass = None
        if len(self._tank_nodes) and len(self._tank_V) == len(self._tank_nodes):
            tank_mass = (self._tank_C * self._tank_V[:, np.newaxis]).sum(axis=0)
        return self._tracker.report(self.segments, tank_mass=tank_mass)

    # ── Tank-model ────────────────────────────────────────────────────────────

    def _detect_tank_nodes(self) -> np.ndarray:
        """Geeft 0-based indices van tankknopen terug."""
        tank_uids = [n.uid for n in self.hyd.net.tanks]
        return np.array(
            [self.node_index[uid] for uid in tank_uids if uid in self.node_index],
            dtype=np.int32,
        )

    def _on_store_resize(self, new_capacity: int) -> None:
        """
        Wordt aangeroepen door SegmentStore._resize() als de capaciteit verdubbelt.
        Schaalt alle exit- en werkbuffers mee zodat ze nooit te klein zijn.
        """

        # De buffers worden gevuld vóórdat een split-lus segmenten toevoegt
        # (en dus een resize kan triggeren): de bestaande inhoud moet mee,
        # anders gaan de exit-concentraties/volumes/mask van deze stap verloren.
        def _grow(old, shape, dtype):
            new = np.zeros(shape, dtype=dtype)
            if old is not None:
                m = min(len(old), len(new))
                new[:m] = old[:m]
            return new

        ns = self.n_species
        self._buf_exit_C = _grow(getattr(self, "_buf_exit_C", None), (new_capacity, ns), np.float64)
        self._buf_exit_V = _grow(getattr(self, "_buf_exit_V", None), new_capacity, np.float64)
        self._buf_wC = _grow(getattr(self, "_buf_wC", None), (new_capacity, ns), np.float64)
        self._buf_exit_mask = _grow(getattr(self, "_buf_exit_mask", None), new_capacity, np.bool_)

    def _rebuild_tank_pipe_cache(self) -> None:
        """
        Herbouw cache van inkomende/uitgaande leidingen per tank.

        Wordt aangeroepen bij __init__ en na elke update_hydraulics(), omdat
        flow reversals de topologie (pipe_start/pipe_end) kunnen wijzigen.
        Voorkomt O(n_tanks × n_pipes) np.where()-aanroepen per tijdstap.
        """
        self._tank_in_pipes = []
        self._tank_out_pipes = []
        for tank_node in self._tank_nodes:
            self._tank_in_pipes.append(np.where(self.pipe_end == tank_node)[0])
            self._tank_out_pipes.append(np.where(self.pipe_start == tank_node)[0])

    def _get_tank_volumes(self) -> np.ndarray:
        """Huidige tankvolumes [m³] via epynet.

        EPYnetDTD noemt deze property `tank_volume` (EN_TANKVOLUME, actueel
        berekend volume), niet `volume` zoals de oude epynet — `n.volume`
        bestaat niet op EPYnetDTD's Tank en gaf hier voorheen altijd de
        stille 1000.0-fallback, voor élke tank, ongeacht het echte volume.
        """
        from . import units as _u

        # Uit de toestand van de laatste solve(): bij hydraulics='eps' staat
        # EPANET na het oplossen al op de volgende periode (EN_nextH), dus het
        # live volume zou het volume aan het EINDE van de periode zijn.
        get_vol = getattr(self.hyd, "get_tank_volumes", None)
        if callable(get_vol):
            try:
                vols = np.asarray(get_vol(), dtype=np.float64)
            except RuntimeError:
                vols = None
            if vols is not None and len(vols) == len(self._tank_nodes):
                return vols.copy()

        # EPANET geeft tankvolume in ft³ bij US-flow-eenheden (net als lengte in ft).
        get_units = getattr(self.hyd, "_get_flow_units", None)
        units = get_units() if callable(get_units) else "CMH"
        volumes = []
        for n in self.hyd.net.tanks:
            try:
                volumes.append(float(_u.volume_to_m3(float(n.tank_volume), units)))
            except Exception as exc:
                # Geen stille standaardwaarde: een verkeerd tankvolume geeft
                # een verkeerde menging zonder dat de gebruiker het ziet.
                raise RuntimeError(
                    f"Tankvolume van tank '{getattr(n, 'uid', '?')}' kon niet "
                    f"worden uitgelezen of omgerekend ({type(exc).__name__}: {exc})."
                ) from exc
        return np.array(volumes, dtype=np.float64) if volumes else np.array([])

    def _update_tanks(
        self,
        node_C: np.ndarray,  # (node_count, n_species)
        flow: np.ndarray,
        decay_k: np.ndarray,
        dt: float,
        exit_mask: np.ndarray | None = None,
        n: int | None = None,
    ) -> np.ndarray:
        """
        Massabehoudend CSTR-tankmodel (impliciet Euler) met tankmassa als toestand.

        Per stap, per tank (V_start = huidig tankvolume):
            V_in    = Σ volume van de segmenten die de tank deze stap bereiken
            C_in    = volumegewogen concentratie van die segmenten
            V_after = V_start + V_in − Q_out·dt          (≥ 1e-9)
            M_new   = (M_old + V_in·C_in) / (1 + Q_out·dt/V_after + k·dt)
            C_new   = M_new / V_after

        Dit is exact massabehoudend: M_new − M_old = V_in·C_in − Q_out·dt·C_new
        − k·M_new·dt, met Q_out·dt·C_new de massa die via _release_tanks() als
        nieuw segment de uitgaande leidingen in gaat. Instroom komt uit de
        daadwerkelijk aangekomen segmenten (niet uit het hydraulische debiet:
        node_C[tank] was 0 op stappen zonder aankomst → verdunning uit het niets).

        Zonder exit_mask wordt de oude (niet massabehoudende) variant gebruikt:
        tank_step_implicit() met hydraulisch Q_in, zonder afgifte aan leidingen.
        """
        from .lta import tank_step_implicit

        n_tanks = len(self._tank_nodes)
        self._tank_release = []
        if n_tanks == 0:
            return node_C

        if exit_mask is None:
            Q_in = self._buf_Q_in[:n_tanks]
            Q_in[:] = 0.0
            Q_out = self._buf_Q_out[:n_tanks]
            Q_out[:] = 0.0
            C_in = self._buf_C_in[:n_tanks]
            C_in[:] = 0.0
            for ti, tank_node in enumerate(self._tank_nodes):
                ip, op = self._tank_in_pipes[ti], self._tank_out_pipes[ti]
                Q_in[ti] = flow[ip].sum() if len(ip) else 0.0
                Q_out[ti] = flow[op].sum() if len(op) else 0.0
                C_in[ti] = node_C[tank_node]
            if len(self._tank_V) == n_tanks:
                tank_step_implicit(self._tank_C, Q_in, C_in, Q_out, self._tank_V, decay_k, dt)
                node_C[self._tank_nodes] = self._tank_C
            return node_C

        if len(self._tank_V) != n_tanks:
            return node_C

        n_act = self.segments.n if n is None else n
        em = exit_mask[:n_act]
        exit_idx = np.where(em)[0] if em.any() else np.empty(0, dtype=np.int64)
        exit_end = self.pipe_end[self.segments.pipe[exit_idx]] if exit_idx.size else exit_idx

        V_in = np.zeros(n_tanks)
        C_in = np.zeros((n_tanks, self.n_species))
        Q_out = np.zeros(n_tanks)
        arrivals: list = [np.empty(0, dtype=np.int64)] * n_tanks
        for ti, tank_node in enumerate(self._tank_nodes):
            op = self._tank_out_pipes[ti]
            Q_out[ti] = flow[op].sum() if len(op) else 0.0
            idx = exit_idx[exit_end == tank_node] if exit_idx.size else exit_idx
            arrivals[ti] = idx
            if idx.size:
                vols = self.segments.volume[idx]
                v_tot = float(vols.sum())
                if v_tot > 0.0:
                    V_in[ti] = v_tot
                    C_in[ti] = (self.segments.C[idx] * vols[:, np.newaxis]).sum(axis=0) / v_tot

        V_start = np.asarray(self._tank_V, dtype=np.float64)
        M_old = self._tank_C * V_start[:, np.newaxis]
        V_after = np.maximum(V_start + V_in - Q_out * dt, 1e-9)
        denom = 1.0 + (Q_out * dt / V_after)[:, np.newaxis] + decay_k[np.newaxis, :] * dt
        M_new = (M_old + V_in[:, np.newaxis] * C_in) / denom
        C_new = M_new / V_after[:, np.newaxis]
        parcel_ti = [ti for ti in range(n_tanks) if self._tank_models[ti] in ("FIFO", "LIFO")]
        cstr_mask = np.array([0.0 if ti in parcel_ti else 1.0 for ti in range(n_tanks)])

        if self._tracker:
            self._tracker.record_tank_decay(
                (decay_k[np.newaxis, :] * M_new * dt * cstr_mask[:, np.newaxis]).sum(axis=0)
            )

        self._tank_C[:] = C_new
        self._tank_V = V_after

        # FIFO/LIFO-tanks: eigen parcelberekening (overschrijft de CSTR-waarden)
        for ti in parcel_ti:
            avg, vol_tot = self._parcel_step(ti, arrivals[ti], flow, dt, decay_k)
            self._tank_C[ti] = avg
            self._tank_V[ti] = vol_tot

        node_C[self._tank_nodes] = self._tank_C

        # Afgifte wordt na _handle_exits toegevoegd (segmentarrays mogen tijdens
        # de exitverwerking niet groeien: exit_mask hoort bij de oude n).
        # FIFO/LIFO-afgifte staat al in _tank_release (_parcel_step).
        for ti in range(n_tanks):
            if ti in parcel_ti:
                continue
            for p in self._tank_out_pipes[ti]:
                vol = float(flow[p]) * dt
                if vol > 0.0:
                    self._tank_release.append((int(p), vol, C_new[ti].copy(), None))
        return node_C

    def _tank_parcel_solutions(self) -> list[int]:
        """PHREEQC-oplossingnummers van het water in FIFO/LIFO-tanks (voor garbage_collect)."""
        return [int(p[2]) for dq in self._tank_parcels for p in dq if p[2] is not None]

    def _init_parcel_tank(self, ti: int) -> None:
        """Vul een FIFO/LIFO-tank met één parcel: het beginwater op het tankvolume."""
        v = float(self._tank_V[ti])
        geo = self._geochem
        sol = geo.background_number if (geo is not None and hasattr(geo, "sol_ids")) else None
        self._tank_parcels[ti] = deque([[v, self._tank_C[ti].copy(), sol]]) if v > 0.0 else deque()

    def _parcel_step(
        self,
        ti: int,
        arrivals: np.ndarray,
        flow: np.ndarray,
        dt: float,
        decay_k: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """
        FIFO/LIFO-tank voor één stap.

        Aankomst: elk aangekomen segment wordt een parcel achteraan (volume, C en
        oplossingnummer worden overgenomen). Afgifte: er gaat Q_out·dt uit de tank,
        bij FIFO van voren (oudste eerst), bij LIFO van achteren (nieuwste eerst).
        Elk afgegeven stuk wordt verdeeld over de uitgaande leidingen naar debiet
        en komt in _tank_release terecht, met het oplossingnummer van het parcel.

        Geeft de volumegewogen gemiddelde concentratie en het totale volume terug.
        Bij een lege tank gaat er niets uit, ook al zegt het hydraulische model iets anders.
        """
        parcels = self._tank_parcels[ti]
        lifo = self._tank_models[ti] == "LIFO"
        geo = self._geochem
        has_sol = geo is not None and hasattr(geo, "sol_ids")

        # aankomst
        for i in np.asarray(arrivals, dtype=np.int64):
            v = float(self.segments.volume[i])
            if v <= 0.0:
                continue
            sol = int(geo.sol_ids[i]) if has_sol else None
            parcels.append([v, self.segments.C[i].copy(), sol])
            self._parcel_in[ti] += v

        # chemisch verval (C-ruimte). In PhreeqSolutionMode krijgen de segmenten geen C-verval
        # (de solver geeft geen kinetiek aan PHREEQC door), dus de parcels ook niet.
        if parcels and not has_sol and np.any(decay_k):
            factor = np.exp(-np.asarray(decay_k, dtype=np.float64) * dt)
            mass_before = sum(p[0] * p[1] for p in parcels)
            for p in parcels:
                p[1] = p[1] * factor
            if self._tracker:
                self._tracker.record_tank_decay(mass_before - sum(p[0] * p[1] for p in parcels))

        # afgifte
        op = self._tank_out_pipes[ti]
        q_tot = float(flow[op].sum()) if len(op) else 0.0
        remaining = q_tot * dt
        pieces: list = []
        while remaining > 0.0 and parcels:
            p = parcels[-1] if lifo else parcels[0]
            take = min(p[0], remaining)
            pieces.append((take, p[1].copy(), p[2]))
            p[0] -= take
            remaining -= take
            self._parcel_out[ti] += take
            if p[0] <= 1e-12:
                parcels.pop() if lifo else parcels.popleft()

        if q_tot > 0.0:
            for vol_piece, C_piece, sol in pieces:
                for p in op:
                    share = float(flow[p]) / q_tot
                    if share > 0.0:
                        self._tank_release.append((int(p), vol_piece * share, C_piece, sol))

        vol_tot = float(sum(p[0] for p in parcels))
        if vol_tot > 0.0:
            avg = sum(p[0] * p[1] for p in parcels) / vol_tot
        else:
            avg = self._tank_C[ti].copy()
        return np.asarray(avg, dtype=np.float64), vol_tot

    def _release_tanks(self, flow: np.ndarray, dt: float) -> None:
        """Voeg het door _update_tanks berekende tankwater toe als segmenten (x = 0)."""
        for item in getattr(self, "_tank_release", ()):
            p, vol, C = item[0], item[1], item[2]
            sol = item[3] if len(item) > 3 else None
            self.segments.add(pipe=p, x=0.0, volume=vol, C_vector=C)
            if sol is not None and self._geochem is not None and hasattr(self._geochem, "sol_ids"):
                self._geochem.on_segment_added(
                    self.segments.n - 1, self._geochem.copy_solution(sol)
                )
            else:
                self._sync_geochem_new_segment()
        self._tank_release = []

    # ── Oplossingnummer-modus (PhreeqSolutionMode) ─────────────────────────────

    def _build_node_inflows(
        self,
        exit_mask: np.ndarray,
        flow: np.ndarray,
        n: int,
        ext_V: np.ndarray | None = None,
        dt: float | None = None,
    ) -> list[list[tuple[int, float]]]:
        """
        Bouw per knoop een lijst van (oplossingnummer, debiet)-paren voor
        de segmenten die deze stap de knoop bereiken.

        Analoog aan ``node_mixing_multi`` / ``_node_mixing_kernel`` in
        ``lta.py``, maar met PHREEQC-oplossingnummers (``self._geochem.
        sol_ids``) in plaats van concentratievectoren als last te mengen
        grootheid — nodig omdat ``PhreeqSolutionMode`` geen gebruik maakt
        van de C-matrix.  Het debiet wordt hier ongenormaliseerd doorgegeven
        (net als ``flow`` in de kernel); ``PhreeqSolutionMode.apply_mixing``
        normaliseert zelf naar fracties per knoop.

        Parameters
        ----------
        exit_mask : (capacity,) bool — welke segmenten deze stap exiten
        flow      : (n_pipes,) debiet per leiding
        n         : aantal actieve segmenten

        Returns
        -------
        list van lengte ``node_count``; element ``nd`` is een lijst van
        ``(sol_num, debiet)``-paren voor knoop ``nd`` (leeg als er geen
        segment deze stap die knoop bereikt).
        """
        node_inflows: list[list[tuple[int, float]]] = [[] for _ in range(self.node_count)]
        em = exit_mask[:n]
        sol_ids = self._geochem.sol_ids
        exit_idx = np.where(em)[0]
        for i in exit_idx:
            p = int(self.segments.pipe[i])
            nd = int(self.pipe_end[p])
            w = float(flow[p])
            node_inflows[nd].append((int(sol_ids[i]), w))

        # Externe instroom (negatieve vraag) telt mee in de menging, met zijn eigen
        # oplossing. ext_V is een volume per stap; /dt geeft een debiet, dezelfde
        # eenheid als de segmentdebieten hierboven.
        if ext_V is not None and dt:
            for nd_np in np.where(ext_V > 0.0)[0]:
                nd = int(nd_np)
                if not self._node_active_out.get(nd):
                    continue
                node_inflows[nd].append((self._ext_solution_for(nd), float(ext_V[nd]) / float(dt)))
        return node_inflows

    def _phreeq_mixed_number(self, node_idx: int) -> int | None:
        """Oplossingnummer na apply_mixing voor deze knoop, of None."""
        node_sols = getattr(self._geochem, "_node_solutions", None)
        if not node_sols:
            return None
        return node_sols.get(int(node_idx))

    def _assign_phreeq_mixed(self, seg_indices, node_ids) -> None:
        """
        Koppel doorgaande exit-segmenten aan de gemengde knoopoplossing.

        Elk segment krijgt een eigen PHREEQC-kopie: delen van één nummer
        zou latere kinetiek de oplossing van een ander segment muteren.
        Ontbreekt een mengresultaat, dan blijft het bestaande sol_ids-nummer.
        """
        geo = self._geochem
        for seg_i, nd in zip(seg_indices, node_ids):
            mixed = self._phreeq_mixed_number(int(nd))
            if mixed is None:
                continue
            geo.sol_ids[int(seg_i)] = geo.copy_solution(mixed)

    # ── Exit-verwerking ───────────────────────────────────────────────────────

    # ── Externe instroom en knoopmenging ──────────────────────────────────────

    def set_source_quality(self, node_uid: str, C_vector) -> None:
        """
        Stel de concentratie in van water dat via een externe instroom
        (negatieve vraag, bv. J7 in pulse4.inp) een knoop binnenkomt.

        Standaard 0 (zonder SOURCE in het .inp). Hetzelfde als EPANET met een
        bron van die concentratie. Geldt voor alle stappen tot de volgende
        aanroep.
        """
        idx = self.node_index.get(node_uid)
        if idx is None:
            raise self._unknown_node(node_uid, "set_source_quality: ")
        if self._ext_C is None:
            self._ext_C = np.zeros((self.node_count, self.n_species), dtype=np.float64)
        self._ext_C[idx] = np.asarray(C_vector, dtype=np.float64)

    def set_source_solution(self, node_uid: str, sol_num: int) -> None:
        """
        PhreeqSolutionMode: stel de PHREEQC-oplossing in van water dat via een
        externe instroom (negatieve vraag) een knoop binnenkomt.

        Zonder deze aanroep wordt de achtergrondoplossing van de geochemie-modus
        gebruikt (en daarvoor gewaarschuwd). Geldt tot de volgende aanroep.
        """
        idx = self.node_index.get(node_uid)
        if idx is None:
            raise self._unknown_node(node_uid, "set_source_solution: ")
        self._ext_sol[int(idx)] = int(sol_num)

    def _ext_solution_for(self, nd: int) -> int:
        """Oplossingnummer van de externe instroom van knoop nd (of achtergrond + waarschuwing)."""
        if nd in self._ext_sol:
            return self._ext_sol[nd]
        bg = getattr(self._geochem, "background_number", None)
        if nd not in self._ext_sol_warned:
            self._ext_sol_warned.add(nd)
            import warnings

            warnings.warn(
                f"Knoop {self.node_names[nd]!r} heeft externe instroom maar geen "
                "set_source_solution(): de achtergrondoplossing wordt gebruikt.",
                UserWarning,
                stacklevel=3,
            )
        if bg is None:
            raise ValueError(
                f"Geen oplossing voor externe instroom van knoop {self.node_names[nd]!r}"
            )
        return int(bg)

    def _has_external_inflow(self) -> bool:
        """True als er een knoop met externe instroom en uitgaande leiding is."""
        if self._node_demand is None or self._node_type is None:
            return False
        ok = (self._node_type >= 1) & ~self._is_tank_node
        return bool(np.any(ok & (self._node_demand < 0.0)))

    def _external_volume(self, dt: float) -> np.ndarray:
        """
        Volume [m³] dat deze stap via externe instroom elke knoop binnenkomt.

        Alleen knopen met een uitgaande leiding (anders blijft het water
        nergens) en geen tanks. EPANET negatieve vraag = instroom.
        """
        nc = self.node_count
        ext = np.zeros(nc, dtype=np.float64)
        if self._node_demand is None or self._node_type is None:
            return ext
        if len(self._node_demand) != nc:
            raise ValueError(f"knoopvraag heeft lengte {len(self._node_demand)}, verwacht {nc}")
        q_in = np.maximum(-self._node_demand, 0.0)
        ok = (self._node_type >= 1) & ~self._is_tank_node
        ext[ok] = q_in[ok] * dt
        return ext

    def set_mixed_pipes(self, mask) -> None:
        """
        Behandel de leidingen in ``mask`` als volledig gemengde volumes (zoals
        een tank) in plaats van als Lagrangiaanse segmenten.

        Bedoeld voor leidingen die vaak omkeren (bijna stilstaand heen-en-weer
        water), waar segmenten niet betrouwbaar zijn. De concentratie C_p van de
        leiding verandert met het doorstromende water: C_p ← C_up + (C_p−C_up)·e^(−|Q|Δt/V).
        Uitgaand water heeft C_p. Mask heeft lengte n_pipes; None schakelt dit uit.
        """
        if mask is None:
            self._mixed_mask = None
            return
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.pipe_ids),):
            raise ValueError(f"mask moet lengte {len(self.pipe_ids)} hebben")
        self._mixed_mask = mask
        self._mixed_C = None
        self._mixed_V = None

    def _mixed_prepare(self) -> None:
        """Zet gemengde leidingen klaar: segmenten erin samenvoegen tot C_p."""
        mask = self._mixed_mask
        npipe, ns = len(self.pipe_ids), self.n_species
        V_pipe = self.pipe_length * self.pipe_area
        if self._mixed_C is None:
            # Eerste keer: C_p = volumegewogen gemiddelde van de segmenten die er nu zijn,
            # anders de uitlaatconcentratie.
            self._mixed_C = (
                self._pipe_out_C.copy() if self._pipe_out_C is not None else np.zeros((npipe, ns))
            )
            self._mixed_V = V_pipe.copy()
        n = self.segments.n
        if n > 0:
            sel = np.where(mask[self.segments.pipe[:n]])[0]
            if sel.size:
                p = self.segments.pipe[sel]
                vs = np.zeros(npipe)
                np.add.at(vs, p, self.segments.volume[sel])
                vcs = np.zeros((npipe, ns))
                np.add.at(vcs, p, self.segments.C[sel] * self.segments.volume[sel][:, np.newaxis])
                hit = vs > 0.0
                self._mixed_C[hit] = (self._mixed_V[hit, None] * self._mixed_C[hit] + vcs[hit]) / (
                    self._mixed_V[hit, None] + vs[hit, None]
                )
                self._mixed_V[hit] += vs[hit]
                self.segments.remove(sel.tolist())
        self._pipe_out_C[mask] = self._mixed_C[mask]

    def _mixed_update(self, flow: np.ndarray, node_C: np.ndarray, dt: float) -> None:
        """Verversing van gemengde leidingen met het water van de bovenstroomse knoop."""
        mask = self._mixed_mask
        idx = np.where(mask)[0]
        if idx.size == 0:
            return
        up = self.pipe_start[idx]
        Cup = node_C[up]
        a = np.abs(flow[idx]) * dt / np.maximum(self._mixed_V[idx], 1e-12)
        dec = np.exp(-a)[:, np.newaxis]
        self._mixed_C[idx] = Cup + (self._mixed_C[idx] - Cup) * dec
        self._pipe_out_C[idx] = self._mixed_C[idx]

    def _mix_nodes(
        self,
        exit_mask: np.ndarray,
        n: int,
        ext_V: np.ndarray,
        flow: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Knoopmenging: continu over de doorstroming, zoals EPANET.

        Per leiding bewaren we de concentratie aan het uitlopende einde
        (``_pipe_out_C``): de laatst aangekomen segmenten. Het gewicht van een
        inkomende leiding in een knoop is de hydraulische doorstroom Q·Δt,
        niet het aantal of het volume van de aankomende segmenten. Zo telt elke
        leiding één keer mee, ook als er in deze stap geen segment aankomt.
        Externe instroom weegt met Q_ext·Δt en concentratie C_ext.

        Returns
        -------
        node_C      : (node_count, n_species)  gemengde concentratie per knoop
        node_V_tot  : (node_count,)            gewicht (m³) per knoop: Σ Q·Δt + V_ext
        mixed_nodes : (node_count,) bool       knopen die menging nodig hebben:
                                               ≥2 inkomende leidingen of externe instroom
        """
        nc, ns = self.node_count, self.n_species
        npipe = len(self.pipe_ids)
        if self._pipe_out_C is None or self._pipe_out_C.shape != (npipe, ns):
            self._pipe_out_C = np.zeros((npipe, ns), dtype=np.float64)

        # 1. Aankomsten van deze stap: nieuwe uitlaat-concentratie per leiding
        idx = np.where(exit_mask[:n])[0]
        pipe_idx = self.segments.pipe[idx]
        V_arr = self.segments.volume[idx]
        pV = np.zeros(npipe, dtype=np.float64)
        pVC = np.zeros((npipe, ns), dtype=np.float64)
        np.add.at(pV, pipe_idx, V_arr)
        np.add.at(pVC, pipe_idx, self.segments.C[idx] * V_arr[:, np.newaxis])
        has = pV > 0.0
        self._pipe_out_C[has] = pVC[has] / pV[has, np.newaxis]

        # Welke knopen kregen deze stap daadwerkelijk aankomsten (voor de vlag)
        arr = np.zeros(nc, dtype=np.int32)
        np.add.at(arr, self.pipe_end[pipe_idx], 1)
        self._arrived_nodes = arr > 0

        # 2. Continu gewicht per inkomende leiding (Q·Δt) en knoopmenging
        active_in = flow[:npipe] > self._FLOW_EPS
        W_pipe = np.where(active_in, flow[:npipe] * dt, 0.0)
        node_W = np.zeros(nc, dtype=np.float64)
        node_WC = np.zeros((nc, ns), dtype=np.float64)
        np.add.at(node_W, self.pipe_end, W_pipe)
        np.add.at(node_WC, self.pipe_end, W_pipe[:, np.newaxis] * self._pipe_out_C)

        ext_C = self._ext_C if self._ext_C is not None else np.zeros((nc, ns))
        node_W_tot = node_W + ext_V
        node_WC_tot = node_WC + ext_V[:, np.newaxis] * ext_C

        node_C = (
            self._node_C_hold.copy()
            if self._node_C_hold is not None
            else np.zeros((nc, ns), dtype=np.float64)
        )
        pos = node_W_tot > 0.0
        node_C[pos] = node_WC_tot[pos] / node_W_tot[pos, np.newaxis]

        n_in = np.zeros(nc, dtype=np.int32)
        np.add.at(n_in, self.pipe_end[active_in], 1)
        mixed_nodes = (n_in >= 2) | (ext_V > 0.0)
        return node_C, node_W_tot, mixed_nodes

    def _apply_mixed_outflow(
        self,
        exit_mask: np.ndarray,
        n: int,
        node_C: np.ndarray,
        mixed_nodes: np.ndarray,
    ) -> None:
        """
        Zet de concentratie van segmenten die een gemengde knoop bereiken op
        de gemengde knoopconcentratie. Zo heeft het uitgaande water één
        concentratie. Volume blijft ongemoeid, dus massa blijft behouden.
        """
        idx = np.where(exit_mask[:n])[0]
        if idx.size == 0:
            return
        nd = self.pipe_end[self.segments.pipe[idx]]
        sel = idx[mixed_nodes[nd]]
        if sel.size:
            new_C = node_C[self.pipe_end[self.segments.pipe[sel]]]
            if self._tracker:
                # De menging weegt naar debiet, niet naar het volume dat deze stap
                # aankomt: het verschil in massa apart boeken (report: 'mixing').
                vol = self.segments.volume[sel][:, np.newaxis]
                self._tracker.record_mixing(((new_C - self.segments.C[sel]) * vol).sum(axis=0))
            self.segments.C[sel] = new_C

    def _release_external(
        self,
        flow: np.ndarray,
        ext_V: np.ndarray,
        node_C: np.ndarray,
    ) -> None:
        """
        Laat het externe water de uitgaande leidingen in als nieuwe segmenten
        (x = 0), verdeeld naar debiet, met de gemengde knoopconcentratie.
        Dezelfde volumelogica als _release_tanks.
        """
        nd_list = np.where(ext_V > 0.0)[0]
        if nd_list.size == 0:
            return
        mass_in = np.zeros(self.n_species, dtype=np.float64)
        for nd in nd_list:
            outs = self._node_active_out.get(int(nd), [])
            if not outs:
                continue
            w = np.array([flow[p] for p in outs], dtype=np.float64)
            if w.sum() <= 0.0:
                w = np.ones(len(outs), dtype=np.float64)
            w = w / w.sum()
            C_nd = node_C[nd]
            mixed = self._phreeq_mixed_number(int(nd))  # na apply_mixing: knoopoplossing
            f_nd = float(self._node_pass[nd]) if self._node_pass is not None else 1.0
            for p, wp in zip(outs, w):
                tp = int(self._skip_target[p]) if self._skip_target is not None else int(p)
                if tp != int(p):
                    self._mark_skipped([p], C_nd[np.newaxis, :])
                f_p = f_nd * float(self._skip_pass[p])
                self.segments.add(pipe=tp, x=0.0, volume=float(ext_V[nd] * wp * f_p), C_vector=C_nd)
                if self._tracker and f_p < 1.0:
                    self._tracker.record_outflow_mass(C_nd * ext_V[nd] * wp * (1.0 - f_p))
                if mixed is not None and hasattr(self._geochem, "sol_ids"):
                    self._geochem.on_segment_added(
                        self.segments.n - 1, self._geochem.copy_solution(mixed)
                    )
                else:
                    self._sync_geochem_new_segment()
            if self._ext_C is not None:
                mass_in += ext_V[nd] * self._ext_C[nd]
        if self._tracker and np.any(mass_in != 0.0):
            self._tracker.record_injection_mass(mass_in)

    def _report_nodes(self, node_C: np.ndarray, node_V_tot: np.ndarray) -> np.ndarray:
        """
        Persistente knoopconcentratie (punt 5): bij aankomst de gemengde
        waarde, anders de laatst bekende. Zet ``node_arrived`` voor deze stap.
        """
        nc, ns = self.node_count, self.n_species
        if self._node_C_hold is None:
            self._node_C_hold = np.zeros((nc, ns), dtype=np.float64)
        flowing = node_V_tot > 0.0
        self._node_C_hold[flowing] = node_C[flowing]
        # Reservoir zonder bron: rapporteer de vaste beginkwaliteit (EPANET), ook als
        # het reservoir zelf water ontvangt.
        if self._res_sources and self._res_init_C is not None:
            for _name, _ni, _strength, *_rest in self._res_sources:
                if _strength is None:
                    self._node_C_hold[_ni] = self._res_init_C[_ni]
                elif _ni in self._res_C_now:
                    # Reservoir met bron: EPANET rapporteert de bronconcentratie.
                    self._node_C_hold[_ni] = self._res_C_now[_ni]
        arr = getattr(self, "_arrived_nodes", None)
        self.node_arrived = (
            arr.copy() if arr is not None and arr.shape == (nc,) else np.zeros(nc, dtype=bool)
        )
        return self._node_C_hold.copy()

    def _rebuild_node_routing_cache(self) -> None:
        """
        Bouw gecachede routing-arrays per knoop.

        _node_type[nd] : 0 = eindknoop, 1 = doorgaand, >=2 = splitsing
        _node_out0[nd] : index van de uitgangsleiding met het hoogste debiet
                         (of 0 voor eindknopen — nooit gebruikt).

        Aanroepen bij __init__ en na elke update_hydraulics().
        Maakt het dominante pad in _handle_exits (doorgaand + eindknoop)
        volledig vectoriseerbaar zonder Python-loop.
        """
        nc = self.node_count
        # Alleen uitgaande leidingen met debiet tellen mee: een gesloten
        # afsluiter (of dode tak) is geen uitgang en maakt van een doorgaande
        # knoop geen splitsing.  Heeft een knoop uitsluitend stilstaande
        # uitgangen, dan blijven alle uitgangen staan (segment wacht daar).
        flow, _ = self._get_hydraulics()
        active: dict[int, list] = {}
        for nd in range(nc):
            outs = self._node_outpipes.get(nd, [])
            act = [p for p in outs if flow[p] > self._FLOW_EPS]
            active[nd] = act if act else list(outs)
        self._node_active_out = active
        # CSR van de actieve uitgangen per knoop, aflopend naar debiet (zelfde
        # volgorde als sorted(out, key=-flow) in de splitslus), plus de som.
        ptr = np.zeros(nc + 1, dtype=np.int64)
        for nd in range(nc):
            ptr[nd + 1] = ptr[nd] + len(active[nd])
        outs_csr = np.zeros(int(ptr[-1]), dtype=np.int64)
        tot = np.zeros(nc, dtype=np.float64)
        for nd in range(nc):
            a_nd = active[nd]
            if a_nd:
                srt = sorted(a_nd, key=lambda p: -flow[p])
                outs_csr[ptr[nd] : ptr[nd + 1]] = srt
                tot[nd] = sum(flow[p] for p in srt)
        self._split_ptr = ptr
        self._split_out = outs_csr
        self._split_tot = tot
        node_type = np.array([len(active[i]) for i in range(nc)], dtype=np.int32)
        node_out0 = np.array(
            [max(active[i], key=lambda p: flow[p]) if active[i] else 0 for i in range(nc)],
            dtype=np.int32,
        )
        # Tanks absorberen aankomende segmenten (water gaat de tank in, zie
        # _update_tanks) en geven water af via _release_tanks(): geen doorgaande
        # of splitsende routing, ook niet als er uitgaande leidingen zijn.
        is_tank = np.zeros(nc, dtype=bool)
        if len(self._tank_nodes):
            is_tank[self._tank_nodes] = True
            node_type[self._tank_nodes] = 0
        self._is_tank_node = is_tank
        self._node_type = node_type
        self._node_out0 = node_out0

        # Doorlaatfactor per knoop: het deel van het aankomende water dat de
        # knoop via de uitgaande leidingen verlaat, f = Q_uit / (Q_in + Q_ext).
        # De rest is het verbruik (vraag) van de knoop en verlaat het net. Zonder
        # deze factor hield een segment bij doorgang zijn volle volume, waardoor
        # het watervolume in de leidingen bij elke verbruikende knoop groeide
        # (op Net2 na 12 uur 1,9x de leidinginhoud) en tanks te veel instroom kregen.
        n_pipes = len(self.pipe_ids)
        f_act = np.where(flow[:n_pipes] > self._FLOW_EPS, flow[:n_pipes], 0.0)
        q_in = np.zeros(nc, dtype=np.float64)
        np.add.at(q_in, self.pipe_end, f_act)
        q_out = np.zeros(nc, dtype=np.float64)
        np.add.at(q_out, self.pipe_start, f_act)
        q_ext = np.zeros(nc, dtype=np.float64)
        if self._node_demand is not None and len(self._node_demand) == nc:
            q_ext = np.maximum(-np.asarray(self._node_demand, dtype=np.float64), 0.0)
        den = q_in + q_ext
        with np.errstate(divide="ignore", invalid="ignore"):
            f_pass = np.where(den > 0.0, np.clip(q_out / den, 0.0, 1.0), 1.0)
        f_pass[is_tank] = 1.0
        self._node_pass = f_pass
        # Mengende knopen: twee of meer stromende instromen, of externe instroom.
        # Daar moet elk aankomend segment de knoopmenging ondergaan: een segment
        # mag er niet binnen dezelfde stap doorheen schieten (cascade of
        # overgeslagen afsluiter), anders houdt het zijn eigen concentratie.
        n_in = np.zeros(nc, dtype=np.int32)
        np.add.at(n_in, self.pipe_end[f_act > 0.0], 1)
        self._node_mixing = ((n_in >= 2) | (q_ext > 0.0)) & ~is_tank

    # ── Overshoot-carry bij leidingovergang ───────────────────────────────────

    _MAX_INIT_SEGMENTS = 50  # max beginsegmenten per leiding (set_initial_quality)
    _CARRY_EPS = 1e-12  # houdt x strikt < L zodat een segment niet in dezelfde stap opnieuw "exit"
    _V_EPS = 1e-12  # [m/s] snelheid waaronder een link als stilstaand geldt
    _FLOW_EPS = (
        1e-7  # [m³/s] onder dit debiet is een link stilstaand (EPANET zet gesloten links op ~3e-8)
    )

    def _ensure_skip_cache(self, dt: float) -> None:
        """
        Bepaal welke afsluiters in deze tijdstap worden overgeslagen en waar
        een segment dat zo'n afsluiter zou binnengaan terechtkomt.

        Overslaan als de afsluiter open is (status ≠ CLOSED, debiet > _FLOW_EPS)
        én korter is dan de afstand per tijdstap (L < v·dt).  Alleen over een
        doorgaande knoop (precies één actieve uitgang) die niet mengt; bij een
        splitsing, een mengende knoop (twee of meer instromen) of een eindknoop
        stroomafwaarts blijft de afsluiter gewoon staan.  Pompen worden op
        dezelfde manier behandeld (lengte 0).
        _skip_target[p] = eerste niet-overgeslagen leiding vanaf p, en
        _skip_time[p]   = de tijd [s] die het segment onderweg in de
        overgeslagen afsluiters doorbrengt (L/v, 0 bij lengte 0).
        """
        if self._skip_dt == dt:
            return
        n_pipes = len(self.pipe_ids)
        tgt = np.arange(n_pipes, dtype=np.int32)
        tsk = np.zeros(n_pipes, dtype=np.float64)
        fpass = np.ones(n_pipes, dtype=np.float64)
        skip = np.zeros(n_pipes, dtype=bool)
        zero_len = self._valve_mask | self._pump_mask
        if self._skip_short_valves and zero_len.any():
            flow, vel = self._get_hydraulics()
            self._valve_closed = self.hyd.get_closed_mask()
            skip = (
                zero_len
                & ~self._valve_closed
                & (flow > self._FLOW_EPS)
                & (self.pipe_length < vel * dt)
            )
            if skip.any():
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_own = np.where(skip, self.pipe_length / np.maximum(vel, 1e-12), 0.0)
                for _ in range(64):  # ketens van opeenvolgende afsluiters
                    cur = tgt
                    sel = (
                        skip[cur]
                        & (self._node_type[self.pipe_end[cur]] == 1)
                        & ~self._is_tank_node[self.pipe_end[cur]]
                        & ~self._node_mixing[self.pipe_end[cur]]
                    )
                    if not sel.any():
                        break
                    tsk[sel] += t_own[cur[sel]]
                    # het segment passeert de knoop aan het eind van de overgeslagen link
                    fpass[sel] *= self._node_pass[self.pipe_end[cur[sel]]]
                    tgt[sel] = self._node_out0[self.pipe_end[cur[sel]]]
        self._skip_mask = skip
        self._skip_target = tgt
        self._skip_time = tsk
        self._skip_pass = fpass
        self._skip_dt = dt

    def skip_info(self) -> dict:
        """Diagnostiek: aantal afsluiters en pompen, gesloten en (in de laatste stap) overgeslagen."""
        return {
            "n_valves": int(self._valve_mask.sum()),
            "n_pumps": int(self._pump_mask.sum()),
            "n_closed": int(((self._valve_mask | self._pump_mask) & self._valve_closed).sum()),
            "n_skipped": int(self._skip_mask.sum()),
            "dt": self._skip_dt,
        }

    def _excess_time(self, x: float, pipe: int, vel: np.ndarray) -> float:
        """Tijd [s] dat segment al voorbij het einde van `pipe` is (x > L)."""
        v = float(vel[pipe])
        if v <= 1e-12:
            return 0.0
        return max(x - float(self.pipe_length[pipe]), 0.0) / v

    def _x_after_carry(self, t_excess: float, new_pipe: int, vel: np.ndarray) -> float:
        """Startpositie in `new_pipe` na `t_excess` seconden stroming daarin."""
        L = float(self.pipe_length[new_pipe])
        x = t_excess * float(vel[new_pipe])
        return min(x, L * (1.0 - self._CARRY_EPS))

    def _carry_over_x(self, x, old_pipes, new_pipes, vel, t_skip=None) -> np.ndarray:
        """Vectorized variant van _excess_time + _x_after_carry.

        t_skip : optioneel (n,) tijd [s] die al in overgeslagen afsluiters is
                 doorgebracht en van de overshoot-tijd wordt afgetrokken.
        """
        v_old = vel[old_pipes]
        excess = np.maximum(x - self.pipe_length[old_pipes], 0.0)
        t_ex = np.where(v_old > 1e-12, excess / np.maximum(v_old, 1e-12), 0.0)
        if t_skip is not None:
            t_ex = np.maximum(t_ex - t_skip, 0.0)
        x_new = t_ex * vel[new_pipes]
        return np.minimum(x_new, self.pipe_length[new_pipes] * (1.0 - self._CARRY_EPS))

    def _record_pipe_out_chem(self, pipes, seg_idx):
        """
        PhreeqSolutionMode: bewaar per pijp de chemie (pH, alkaliniteit, koolstof)
        van het laatste segment dat de pijp volledig heeft doorlopen. Dat is de
        uitlaat-chemie van die pijp, de tegenhanger van _pipe_out_C voor concentraties.
        Zonder geochemie is dit een no-op.
        """
        geo = self._geochem
        if geo is None or not hasattr(geo, "sol_ids"):
            return
        if getattr(self, "_pipe_out_ph", None) is None:
            n = len(self.pipe_ids)
            self._pipe_out_ph = np.full(n, np.nan)
            self._pipe_out_alk = np.full(n, np.nan)
            self._pipe_out_ct = np.full(n, np.nan)
        for p, j in zip(np.asarray(pipes), np.asarray(seg_idx)):
            so = geo.get_solution(self.segments, int(j))
            alk = (
                so.species.get("HCO3-", 0)
                + 2 * so.species.get("CO3-2", 0)
                + so.species.get("OH-", 0)
                - so.species.get("H+", 0)
            ) * 1000.0
            self._pipe_out_ph[int(p)] = so.pH
            self._pipe_out_alk[int(p)] = alk
            self._pipe_out_ct[int(p)] = so.total_element("C")

    def _withdraw(self, seg_idx, factor) -> None:
        """
        Vermenigvuldig het volume van segmenten met de doorlaatfactor van de
        knoop (of keten van knopen) die ze passeren; het verschil is verbruik
        en verlaat het net (geboekt als uitstroom in de massabalans).
        """
        seg_idx = np.asarray(seg_idx, dtype=np.int64)
        factor = np.asarray(factor, dtype=np.float64)
        if seg_idx.size == 0 or np.all(factor >= 1.0):
            return
        vol = self.segments.volume[seg_idx]
        removed = vol * (1.0 - factor)
        if self._tracker:
            m = (self.segments.C[seg_idx] * removed[:, np.newaxis]).sum(axis=0)
            if self._demand_out_mass is None:
                self._demand_out_mass = m
            else:
                self._demand_out_mass = self._demand_out_mass + m
        self.segments.volume[seg_idx] = vol * factor

    def _mark_skipped(self, first_p, C, seg_idx=None) -> None:
        """
        Geef de links die een segment overslaat (keten vanaf first_p tot
        _skip_target[first_p]) de concentratie van dat segment als
        uitlaatconcentratie. Anders zien de knopen achter een overgeslagen
        afsluiter of pomp nooit een aankomst en blijven ze op hun beginwaarde
        staan. seg_idx (optioneel) voor de chemie in PhreeqSolutionMode.
        """
        first_p = np.atleast_1d(np.asarray(first_p, dtype=np.int64))
        if first_p.size == 0:
            return
        tgt = np.asarray(self._skip_target, dtype=np.int64)[first_p]
        C = np.asarray(C, dtype=np.float64).reshape(first_p.size, -1)
        cur = first_p.copy()
        for _ in range(64):
            act = cur != tgt
            if not act.any():
                break
            if self._pipe_out_C is not None:
                self._pipe_out_C[cur[act]] = C[act]
            if seg_idx is not None:
                self._record_pipe_out_chem(cur[act], np.asarray(seg_idx)[act])
            cur[act] = self._node_out0[self.pipe_end[cur[act]]]

    def _cascade_thru(self, thru_idx, old_p, first_p, vel):
        """
        Verplaats doorgaande segmenten over de resterende reistijd van deze stap.

        Na het verlaten van een pijp blijft er reistijd over. Die wordt op de
        volgende pijp gebruikt. Als de volgende pijp ook volledig wordt
        afgelegd en eindigt in een doorgaande knoop, gaat het segment door.
        Stopt bij een splitsing, een mengende knoop (twee of meer instromen:
        daar moet het segment de knoopmenging ondergaan), een eindknoop of een
        pijp die niet volledig wordt afgelegd; daar blijft het segment aan het
        eind liggen en verlaat het de leiding in de volgende stap.
        """
        skip = self._skip_time[first_p]
        C_thru = self.segments.C[thru_idx].copy()  # concentratie per doorlopen segment
        v_old = vel[old_p]
        excess = np.maximum(self.segments.x[thru_idx] - self.pipe_length[old_p], 0.0)
        t_rem = np.where(v_old > 1e-12, excess / np.maximum(v_old, 1e-12), 0.0)
        t_rem = np.maximum(t_rem - skip, 0.0)

        cur = np.asarray(self._skip_target[first_p], dtype=np.int64).copy()
        out_p = cur.copy()
        out_x = np.zeros(len(cur), dtype=np.float64)
        active = np.arange(len(cur))
        for _ in range(256):
            if active.size == 0:
                break
            p = cur[active]
            L = self.pipe_length[p]
            v = vel[p]
            dist = np.where(v > 1e-12, t_rem[active] * v, 0.0)
            end_nd = self.pipe_end[p]
            through = (
                (self._node_type[end_nd] == 1)
                & (~self._is_tank_node[end_nd])
                & (~self._node_mixing[end_nd])
            )
            finish = (dist < L * (1.0 - self._CARRY_EPS)) | (~through) | (v <= 1e-12)
            fa = active[finish]
            out_p[fa] = p[finish]
            out_x[fa] = np.minimum(dist[finish], L[finish] * (1.0 - self._CARRY_EPS))
            # Water dat aan het eind van een pijp tot stilstand komt: de chemie van
            # die pijp is dat water (zie _record_pipe_out_chem).
            self._record_pipe_out_chem(out_p[fa], thru_idx[fa])
            ca = active[~finish]
            if ca.size == 0:
                break
            # volledige pijp doorlopen: het water is er doorheen gegaan, dus de
            # uitlaatconcentratie van die pijp is het concentratie van dit segment
            # (anders zien knopen onderweg de aankomst niet).
            if self._pipe_out_C is not None:
                self._pipe_out_C[cur[ca]] = C_thru[ca]
            self._record_pipe_out_chem(cur[ca], thru_idx[ca])
            # verbruik de reistijd en ga naar de volgende pijp
            t_rem[ca] = t_rem[ca] - self.pipe_length[cur[ca]] / vel[cur[ca]]
            nxt_first = self._node_out0[self.pipe_end[cur[ca]]]
            # ook in de volgende pijpen van de keten kunnen links worden overgeslagen
            self._mark_skipped(nxt_first, C_thru[ca], thru_idx[ca])
            self._withdraw(
                thru_idx[ca],
                self._node_pass[self.pipe_end[cur[ca]]] * self._skip_pass[nxt_first],
            )
            cur[ca] = self._skip_target[nxt_first]
            active = ca
        else:
            # Veiligheidsgrens bereikt: resterende segmenten aan het eind van hun pijp
            if active.size and not getattr(self, "_warned_cascade", False):
                import warnings

                self._warned_cascade = True
                warnings.warn(
                    "Een segment doorliep in één tijdstap meer dan 256 leidingen; de rest "
                    "van de reistijd gaat verloren. Kies een kleinere qual_dt.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            if active.size:
                pa = cur[active]
                out_p[active] = pa
                out_x[active] = self.pipe_length[pa] * (1.0 - self._CARRY_EPS)
        return out_p, out_x

    def _handle_exits(
        self,
        exit_mask: np.ndarray,
        flow: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Verwerk segmenten die het einde van hun leiding bereiken.

        Strategie (drie paden, oplopend in complexiteit):

        1. Doorgaand (node_type == 1) — vectorized
           Segment krijgt nieuwe pipe = node_out0[node] en x = 0.
           Geen Python-loop, geen allocaties.

        2. Eindknoop (node_type == 0) — vectorized kopieer + swap-with-last
           Concentraties/volumes naar exit-buffers; segmenten verwijderd via
           bulk swap-with-last in één vectorized pass.

        3. Splitsing (node_type >= 2) — kleine Python-loop
           Alleen voor splitsingspunten; typisch < 5% van alle exits.
           Segment wordt proportioneel opgesplist naar debiet.

        Returns
        -------
        exited_C : view op _buf_exit_C[:n_exit]  (geen nieuwe array)
        exited_V : view op _buf_exit_V[:n_exit]  (geen nieuwe array)
        """
        n = self.segments.n
        em = exit_mask[:n]

        if not em.any():
            return self._buf_exit_C[:0], self._buf_exit_V[:0]

        exit_idx = np.where(em)[0]  # (n_exit,)
        exit_pipes = self.segments.pipe[exit_idx]  # (n_exit,)
        exit_nodes = self.pipe_end[exit_pipes]  # (n_exit,)
        nd_type = self._node_type[exit_nodes]  # (n_exit,)

        # ── 1. Doorgaand: volledig vectorized ─────────────────────────────
        _, vel = self._get_hydraulics()
        thru_sel = nd_type == 1
        if thru_sel.any():
            thru_idx = exit_idx[thru_sel]
            thru_nd = exit_nodes[thru_sel]
            old_p = self.segments.pipe[thru_idx].copy()
            first_p = self._node_out0[thru_nd]
            new_p = self._skip_target[first_p]  # open korte afsluiters overslaan
            # Overgeslagen leiding krijgt geen segmenten meer: haar uitlaat-
            # concentratie is het water dat er nu doorheen gaat (anders blijft de
            # knoop erachter op een verouderde waarde staan).
            skipped_p = new_p != first_p
            if skipped_p.any():
                self._mark_skipped(
                    first_p[skipped_p], self.segments.C[thru_idx[skipped_p]], thru_idx[skipped_p]
                )
            # Een segment kan in één tijdstap over meerdere korte doorgaande pijpen
            # gaan; de rest-reistijd wordt door de keten gevolgd (zie _cascade_thru).
            # verbruik op de knoop (en op de knopen achter overgeslagen links)
            self._withdraw(thru_idx, self._node_pass[thru_nd] * self._skip_pass[first_p])
            new_p, x_new = self._cascade_thru(thru_idx, old_p, first_p, vel)
            self.segments.pipe[thru_idx] = new_p
            self.segments.x[thru_idx] = x_new
            if self._geochem is not None and hasattr(self._geochem, "sol_ids"):
                self._assign_phreeq_mixed(thru_idx, thru_nd)

        # ── 2. Eindknopen: vectorized kopieer, dan bulk-remove ─────────────
        end_sel = nd_type == 0
        n_end = int(end_sel.sum())
        n_out = 0
        if n_end > 0:
            end_idx = exit_idx[end_sel]
            # Kopieer naar exit-buffers in één bulk-operatie (geen loop).
            # Aankomsten bij een tank verlaten het systeem niet: die massa zit
            # daarna in de tank (zie _update_tanks) en telt dus niet als outflow.
            out_sel = ~self._is_tank_node[exit_nodes[end_sel]]
            out_idx = end_idx[out_sel]
            n_out = int(out_idx.size)
            self._buf_exit_C[:n_out] = self.segments.C[out_idx]
            self._buf_exit_V[:n_out] = self.segments.volume[out_idx]
            # Bij PhreeqSolutionMode (of vergelijkbare modus) moet sol_ids
            # exact dezelfde swap-with-last ondergaan als store.remove()
            # doet — anders raakt sol_ids[i] gekoppeld aan het verkeerde
            # segment. Moet vóór store.remove() gebeuren: die heeft de
            # segmentcount ván vóór de removal nodig.
            if self._geochem is not None and hasattr(self._geochem, "sol_ids"):
                self._geochem.mirror_removal(end_idx.tolist(), self.segments.n)
            # Verwijder via swap-with-last
            self.segments.remove(end_idx.tolist())

        # ── 3. Splitsingen: kleine Python-loop ────────────────────────────
        split_sel = nd_type >= 2
        orig_C = np.empty(self.n_species, dtype=np.float64)
        if split_sel.any():
            # Herbereken exit_idx na mogelijke remove() hierboven:
            # remove() gebruikt swap-with-last waardoor indices kunnen zijn
            # verschoven. Herdetecteer splitsingen op basis van x >= L.
            n2 = self.segments.n
            L2 = self.pipe_length[self.segments.pipe[:n2]]
            x2 = self.segments.x[:n2]
            # Een segment dat deze stap via de doorgaande route in een link zonder
            # lengte (afsluiter, pomp) is gezet, staat op x = 0 = L: dat is geen
            # aankomst. Zonder (L > 0 | x > 0) werd het hier meteen over de knoop
            # erachter verdeeld en sloeg het de knoopmenging over (de knoop bleef
            # de oude uitlaatwaarde van de afsluiter gebruiken).
            em2 = (
                (x2 >= L2)
                & ((L2 > 0.0) | (x2 > 0.0))
                & (vel[self.segments.pipe[:n2]] > self._V_EPS)
            )
            s_idx = np.where(em2)[0]
            s_pipe = self.segments.pipe[s_idx]
            s_nd = self.pipe_end[s_pipe]
            s_type = self._node_type[s_nd]
            split_only = s_idx[s_type >= 2]

            use_phreeq = self._geochem is not None and hasattr(self._geochem, "sol_ids")
            if not use_phreeq and not self._split_loop:
                # Gevectoriseerd (zelfde rekenwerk als de lus hieronder, die alleen
                # nog voor PhreeqSolutionMode nodig is: daar krijgt elk nieuw
                # segment een eigen PHREEQC-kopie).
                self._split_vectorized(split_only, flow, vel)
                split_only = split_only[:0]
            # Snelle paden: de splitslus draait per segment (bij een fijnmazig net
            # miljoenen keren); alleen werk doen als er links worden overgeslagen.
            skip_any = bool(self._skip_mask.any())
            skip_pass = self._skip_pass
            node_pass = self._node_pass
            for seg_i in split_only:
                nd = int(self.pipe_end[self.segments.pipe[seg_i]])
                out = self._node_active_out.get(nd, [])
                if not out:
                    continue
                out_s = sorted(out, key=lambda p: -flow[p])
                tot_flow = sum(flow[p] for p in out_s)
                orig_vol = self.segments.volume[seg_i]
                orig_C[:] = self.segments.C[seg_i]
                if skip_any:
                    self._mark_skipped(
                        np.asarray(out), np.repeat(orig_C[np.newaxis, :], len(out), axis=0)
                    )
                if use_phreeq:
                    self._record_pipe_out_chem(out, [seg_i] * len(out))
                orig_sol = int(self._geochem.sol_ids[seg_i]) if use_phreeq else None
                old_p = int(self.segments.pipe[seg_i])
                t_excess = self._excess_time(float(self.segments.x[seg_i]), old_p, vel)

                tgt0 = int(self._skip_target[out_s[0]])
                self.segments.pipe[seg_i] = tgt0
                self.segments.x[seg_i] = self._x_after_carry(
                    max(t_excess - self._skip_time[out_s[0]], 0.0), tgt0, vel
                )
                if tot_flow <= 0.0:
                    # Geen uitgaande debiet: behoud massabalans door het segment
                    # op het dominante uitgangspad te houden zonder te splitsen.
                    self.segments.volume[seg_i] = orig_vol
                    if use_phreeq and orig_sol is not None:
                        self._geochem.sol_ids[seg_i] = self._geochem.copy_solution(orig_sol)
                    continue
                # Het verbruik van de knoop verlaat het net; de rest wordt naar
                # debiet over de uitgangen verdeeld (en verliest het verbruik van
                # knopen achter overgeslagen links).
                f_nd = float(node_pass[nd])
                if self._tracker and f_nd < 1.0:
                    self._tracker.record_outflow_mass(orig_C * orig_vol * (1.0 - f_nd))
                vol_nd = orig_vol * f_nd
                self.segments.volume[seg_i] = vol_nd * flow[out_s[0]] / tot_flow
                if skip_any and skip_pass[out_s[0]] < 1.0:
                    self._withdraw([seg_i], [skip_pass[out_s[0]]])
                for p in out_s[1:]:
                    tp = int(self._skip_target[p])
                    self.segments.add(
                        pipe=tp,
                        x=self._x_after_carry(max(t_excess - self._skip_time[p], 0.0), tp, vel),
                        volume=vol_nd * flow[p] / tot_flow,
                        C_vector=orig_C,
                    )
                    if skip_any and skip_pass[p] < 1.0:
                        self._withdraw([self.segments.n - 1], [skip_pass[p]])
                    if use_phreeq and orig_sol is not None:
                        copy_num = self._geochem.copy_solution(orig_sol)
                        self._geochem.on_segment_added(self.segments.n - 1, copy_num)

        return self._buf_exit_C[:n_out], self._buf_exit_V[:n_out]

    def _split_vectorized(self, seg, flow, vel) -> None:
        """
        Verdeel segmenten die een splitsing bereiken over de uitgangen, in één
        keer voor alle segmenten (zie de splitslus in _handle_exits voor de regels).
        """
        if seg.size == 0:
            return
        S = self.segments
        seg = np.asarray(seg, dtype=np.int64)
        nd = self.pipe_end[S.pipe[seg]].astype(np.int64)
        ptr, outs, tot = self._split_ptr, self._split_out, self._split_tot
        k = ptr[nd + 1] - ptr[nd]
        has = k > 0
        seg, nd, k = seg[has], nd[has], k[has]
        if seg.size == 0:
            return
        C0 = S.C[seg].copy()
        vol0 = S.volume[seg].copy()
        old_p = S.pipe[seg].astype(np.int64)
        skip_any = bool(self._skip_mask.any())
        tgt_all = np.asarray(self._skip_target, dtype=np.int64)

        # uitgangen per segment, platgeslagen (segmentvolgorde, dan debietvolgorde)
        rep_seg = np.repeat(np.arange(seg.size), k)
        start = np.repeat(ptr[nd], k)
        within = np.arange(rep_seg.size) - np.repeat(np.cumsum(k) - k, k)
        out_flat = outs[start + within]
        if skip_any:
            self._mark_skipped(out_flat, C0[rep_seg])

        # resterende reistijd na het leidingeinde
        v_old = vel[old_p]
        excess = np.maximum(S.x[seg] - self.pipe_length[old_p], 0.0)
        t_ex = np.where(v_old > 1e-12, excess / np.maximum(v_old, 1e-12), 0.0)

        def carry(t, p_out):
            tp = tgt_all[p_out]
            tt = np.maximum(t - self._skip_time[p_out], 0.0)
            x_new = np.minimum(tt * vel[tp], self.pipe_length[tp] * (1.0 - self._CARRY_EPS))
            return tp, x_new

        # eerste (grootste) uitgang: het segment zelf
        p0 = outs[ptr[nd]]
        tp0, x0 = carry(t_ex, p0)
        S.pipe[seg] = tp0
        S.x[seg] = x0

        tot_nd = tot[nd]
        pos = tot_nd > 0.0  # zonder uitgaand debiet: niet splitsen, volume behouden
        f_nd = self._node_pass[nd]
        vol_nd = vol0 * f_nd
        if self._tracker:
            dm = (C0[pos] * (vol0[pos] * (1.0 - f_nd[pos]))[:, np.newaxis]).sum(axis=0)
            if np.any(dm != 0.0):
                self._tracker.record_outflow_mass(dm)
        with np.errstate(divide="ignore", invalid="ignore"):
            share0 = np.where(pos, flow[p0] / tot_nd, 1.0)
        S.volume[seg] = np.where(pos, vol_nd * share0, vol0)
        if skip_any:
            sp0 = self._skip_pass[p0]
            w = pos & (sp0 < 1.0)
            if w.any():
                self._withdraw(seg[w], sp0[w])

        # overige uitgangen: nieuwe segmenten
        extra = pos[rep_seg] & (within > 0)
        if extra.any():
            r = rep_seg[extra]
            p = out_flat[extra]
            tp, xn = carry(t_ex[r], p)
            vol = vol_nd[r] * flow[p] / tot_nd[r]
            n_before = S.n
            S.add_many(tp, xn, vol, C0[r])
            if skip_any:
                sp = self._skip_pass[p]
                w = sp < 1.0
                if w.any():
                    self._withdraw(n_before + np.where(w)[0], sp[w])

    # ── Hulpfuncties ──────────────────────────────────────────────────────────

    @staticmethod
    def _broadcast_kwall(k_wall, n_pipes, n_species):
        if k_wall.ndim == 1:
            return np.broadcast_to(k_wall[np.newaxis, :], (n_pipes, n_species)).copy()
        if k_wall.shape == (n_pipes, n_species):
            return k_wall
        raise ValueError(
            f"k_wall shape {k_wall.shape} past niet op (n_pipes={n_pipes}, n_species={n_species})"
        )

    def geochem_report(self, C_vec: np.ndarray) -> dict:
        """
        Geeft geochemisch rapport terug voor een concentratieprofiel.

        Bevat Langelier Saturation Index en verzadigingsindices voor
        relevante mineralen. Vereist dat geochem is geconfigureerd.

        Parameters
        ----------
        C_vec : (n_species,) concentratieprofiel [zelfde eenheden als SpeciesMap]

        Returns
        -------
        dict met 'lsi', 'saturation_indices', 'pH', 'species'
        """
        if self._geochem is None:
            return {"error": "Geen GeochemSolver geconfigureerd (geochem=None)"}

        lsi = self._geochem.langelier_index(C_vec)
        si = self._geochem.saturation_indices(C_vec)

        # Lees pH terug als aanwezig in SpeciesMap
        ph_idx = self._geochem.smap.ph_index
        pH = float(C_vec[ph_idx]) if ph_idx is not None else None

        return {
            "lsi": lsi,
            "saturation_indices": si,
            "pH": pH,
            "species": {
                name: float(C_vec[i]) for i, name in enumerate(self._geochem.smap.species_names)
            },
        }

    def __repr__(self) -> str:
        geo_str = f" geochem={self._geochem.smap.species_names}" if self._geochem else ""
        T_str = f" T={self._temperature}°C" if self._temperature is not None else ""
        L_str = f" lek={self._leakage_fraction:.0%}" if self._leakage_fraction > 0 else ""
        return (
            f"<NzingaFlowSolver "
            f"pipes={len(self.pipe_ids)} nodes={self.node_count} "
            f"n_species={self.n_species} "
            f"tanks={len(self._tank_nodes)} "
            f"wall={'yes' if self._k_wall_vol is not None else 'no'}"
            f"{geo_str}{T_str}{L_str} "
            f"segments={self.segments.n}>"
        )
