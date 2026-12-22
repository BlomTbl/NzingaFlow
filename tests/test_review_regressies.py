"""
Regressietests voor de review van december 2026 (zie CHANGELOG, "Review 2").

R1  Pompen laten water door (include_pumps, standaard aan); een gesloten pomp blokkeert
R2  Afsluiters laten water door met de standaardinstelling (include_valves=True)
R3  Tijdsimulatie (hydraulics='eps'): tankvolume en controls volgen EPANET;
    'snapshot' waarschuwt bij tanks/controls
R4  Verbruik op een doorgaande knoop verlaat het net: leidinginhoud blijft L·A,
    tankinstroom = EPANET-instroom, massabalans sluit
R5  Knopen achter overgeslagen afsluiters in een keten krijgen de aankomst
R6  Reservoir met CONCEN-bron rapporteert de bronconcentratie (zoals EPANET)
R7  Stilstaand debiet (EPANET Q_STAGNANT) geeft snelheid en debiet 0
R8  Afsluiter vlak voor een splitsing: het water telt mee in de knoopmenging
R9  Wandreactie met een pomp in het net: geen oneindige k_wall
R10 Doorrekenen voorbij de duur in het .inp
R11 update_hydraulics binnen dezelfde EPANET-periode zet het tankvolume niet terug
R12 Een segment schiet niet ongemengd door een mengende doorgaande knoop
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nzingaflow import NzingaFlowSolver
from nzingaflow.eps import EPSRunner
from nzingaflow.hydraulics import EPANET_Q_STAGNANT_M3S, HydraulicModel

pytestmark = pytest.mark.requires_epynet


def _inp(tmp_path, text, name="net.inp"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _epanet_quality(inp, qualstep=10):
    """EPANET-kwaliteit {t: {knoop: C}} op de hydraulische momenten, met een fijne kwaliteitsstap."""
    from epynet.enum import EN_NodeProperty, EN_TimeParameter
    from epynet.network import Network
    from epynet.solver import HydraulicAndQualitySolver

    net = Network(inp)
    net.EN_settimeparam(EN_TimeParameter.EN_QUALSTEP, qualstep)
    ids = [n.uid for n in net.nodes]
    out = {}
    HydraulicAndQualitySolver(net).solve_time_steps(
        lambda t: out.__setitem__(
            int(t), dict(zip(ids, net.EN_getnodevalues(EN_NodeProperty.EN_QUALITY)))
        ),
        callback_before_advance=True,
    )
    return out


def _init_quality(solver):
    """Beginkwaliteit uit het .inp ([QUALITY]), zoals EPANET die gebruikt."""
    from epynet.enum import EN_NodeProperty

    net = solver.hyd.net
    C0 = np.zeros((solver.node_count, solver.n_species))
    for nm, i in solver.node_index.items():
        C0[i, 0] = net.EN_getnodevalue(net.EN_getnodeindex(nm), EN_NodeProperty.EN_INITQUAL)
    return C0


def _run(solver, duration, qual_dt=30.0, hyd_dt=3600.0, record_every=None, C0=None):
    if C0 is None:
        C0 = _init_quality(solver)
    solver.set_initial_quality(C0, dt=qual_dt)
    rec = record_every or int(3600 / qual_dt)
    runner = EPSRunner(solver, qual_dt=qual_dt, hyd_dt=hyd_dt, duration=duration)
    return runner.run(decay_k=np.zeros(solver.n_species), record_every=rec)


# ── netwerken ────────────────────────────────────────────────────────────────

NET_POMP = """[TITLE]
reservoir via pomp
[JUNCTIONS]
 J1 0 0
 J2 0 10
[RESERVOIRS]
 R1 10
[PIPES]
 P1 J1 J2 200 150 100 0 Open
[PUMPS]
 PU1 R1 J1 HEAD C1
[CURVES]
 C1 10 40
[QUALITY]
 R1 5
[TIMES]
 Duration 4:00
 Hydraulic Timestep 1:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

NET_POMP_DICHT = """[TITLE]
gesloten pomp naast een open leiding
[JUNCTIONS]
 J1 0 10
[RESERVOIRS]
 R1 50
 R2 50
[PIPES]
 P2 R2 J1 100 150 100 0 Open
[PUMPS]
 PU1 R1 J1 HEAD C1
[CURVES]
 C1 10 40
[STATUS]
 PU1 CLOSED
[QUALITY]
 R1 5
[TIMES]
 Duration 3:00
 Hydraulic Timestep 1:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

NET_KLEP = """[TITLE]
reservoir via afsluiter
[JUNCTIONS]
 J1 0 0
 J2 0 0
 J3 0 10
[RESERVOIRS]
 R1 50
[PIPES]
 P1 R1 J1 100 150 100 0 Open
 P2 J2 J3 100 150 100 0 Open
[VALVES]
 V1 J1 J2 150 TCV 2 0
[QUALITY]
 R1 5
[TIMES]
 Duration 3:00
 Hydraulic Timestep 1:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

# Pomp vult tank T1; controls zetten de pomp uit/aan op tankniveau; J2 heeft een
# vraagpatroon, zodat de tank vult en leegloopt.
NET_TANK = """[TITLE]
tank met pomp en controls
[JUNCTIONS]
 J1 0 0
 J2 0 40 D1
[RESERVOIRS]
 R1 10
[TANKS]
 T1 20 2 1 6 8 0
[PIPES]
 P1 J1 T1 100 200 120 0 Open
 P2 T1 J2 400 150 120 0 Open
[PUMPS]
 PU1 R1 J1 HEAD C1
[CURVES]
 C1 60 40
[PATTERNS]
 D1 0.5 0.5 1.5 1.5 1.0 0.3 0.3 1.8
[CONTROLS]
 LINK PU1 CLOSED IF NODE T1 ABOVE 5
 LINK PU1 OPEN IF NODE T1 BELOW 2.5
[QUALITY]
 R1 10
[TIMES]
 Duration 8:00
 Hydraulic Timestep 1:00
 Pattern Timestep 1:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

# Lijn met verbruik op elke knoop (geen mengknopen: transport is dan exact massabehoudend)
NET_LIJN = """[TITLE]
lijn met verbruik
[JUNCTIONS]
 J1 0 10 D1
 J2 0 10 D1
 J3 0 10 D1
[RESERVOIRS]
 R1 50
[PIPES]
 P1 R1 J1 300 200 100 0 Open
 P2 J1 J2 300 200 100 0 Open
 P3 J2 J3 300 200 100 0 Open
[PATTERNS]
 D1 1.0 2.0 0.5 1.5
[QUALITY]
 R1 1
[TIMES]
 Duration 4:00
 Hydraulic Timestep 1:00
 Pattern Timestep 1:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

# Keten korte leiding → afsluiter → korte leiding → afsluiter: één segment gaat in
# één stap door de hele keten (cascade) en slaat beide afsluiters over.
NET_KETEN = """[TITLE]
keten van afsluiters
[JUNCTIONS]
 J1 0 0
 J2 0 0
 J3 0 0
 J4 0 0
 J5 0 20
[RESERVOIRS]
 R1 50
[PIPES]
 P1 R1 J1 1 150 100 0 Open
 P2 J2 J3 1 150 100 0 Open
 P3 J4 J5 200 150 100 0 Open
[VALVES]
 V1 J1 J2 150 TCV 2 0
 V2 J3 J4 150 TCV 2 0
[QUALITY]
 R1 5
[TIMES]
 Duration 2:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

NET_BRON = """[TITLE]
reservoir met CONCEN-bron
[JUNCTIONS]
 J1 0 10
[RESERVOIRS]
 R1 50
[PIPES]
 P1 R1 J1 100 150 100 0 Open
[PATTERNS]
 Q1 1.0 2.0 0.5
[SOURCES]
 R1 CONCEN 4 Q1
[TIMES]
 Duration 3:00
 Hydraulic Timestep 1:00
 Pattern Timestep 1:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""

# Afsluiter V1 eindigt op J9, waar ook R2 instroomt en die zich splitst.
NET_SPLITS = """[TITLE]
afsluiter voor een mengende splitsing
[JUNCTIONS]
 VX 0 0
 J9 0 0
 J10 0 15
 J11 0 25
[RESERVOIRS]
 R1 50
 R2 50
[PIPES]
 P1 R1 VX 50 150 100 0 Open
 P2 R2 J9 80 150 100 0 Open
 P3 J9 J10 100 150 100 0 Open
 P4 J9 J11 120 150 100 0 Open
[VALVES]
 V1 VX J9 150 TCV 2 0
[QUALITY]
 R1 100
[TIMES]
 Duration 2:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""


# ── R1: pompen ───────────────────────────────────────────────────────────────


def test_r1_water_gaat_door_een_pomp(tmp_path):
    inp = _inp(tmp_path, NET_POMP)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 4 * 3600)
    j2 = s.node_index["J2"]
    assert res[-1, j2, 0] == pytest.approx(5.0, abs=1e-6)
    assert s.skip_info()["n_pumps"] == 1


def test_r1_zonder_pompen_stopt_het_transport(tmp_path):
    """Oude gedrag (include_pumps=False): het reservoirwater komt er niet door."""
    inp = _inp(tmp_path, NET_POMP)
    s = NzingaFlowSolver(inp, n_species=1, include_pumps=False)
    res = _run(s, 4 * 3600)
    assert res[-1, s.node_index["J2"], 0] == pytest.approx(0.0, abs=1e-9)


def test_r1_gesloten_pomp_blokkeert(tmp_path):
    inp = _inp(tmp_path, NET_POMP_DICHT)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 3 * 3600)
    assert res[-1, s.node_index["J1"], 0] == pytest.approx(0.0, abs=1e-9)


def test_r1_pompsnelheid_is_positief_als_hij_draait(tmp_path):
    hm = HydraulicModel(_inp(tmp_path, NET_POMP), include_pumps=True)
    hm.solve()
    flow, vel, _ = hm.get_hydraulic_state()
    pm = hm.get_pump_mask()
    assert pm.sum() == 1 and flow[pm][0] > 0.0 and vel[pm][0] > 0.0


# ── R2: afsluiters standaard mee ────────────────────────────────────────────


def test_r2_afsluiter_laat_water_door_met_standaardinstelling(tmp_path):
    inp = _inp(tmp_path, NET_KLEP)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 3 * 3600)
    assert res[-1, s.node_index["J3"], 0] == pytest.approx(5.0, abs=1e-6)


def test_r2_zonder_afsluiters_stopt_het_transport(tmp_path):
    inp = _inp(tmp_path, NET_KLEP)
    s = NzingaFlowSolver(inp, n_species=1, include_valves=False)
    res = _run(s, 3 * 3600)
    assert res[-1, s.node_index["J3"], 0] == pytest.approx(0.0, abs=1e-9)


# ── R3: tijdsimulatie ───────────────────────────────────────────────────────


def _epanet_tank_volumes(inp):
    from epynet.enum import EN_NodeProperty
    from epynet.network import Network
    from epynet.solver import HydraulicSolver

    net = Network(inp)
    k = net.EN_getnodeindex("T1")
    out = {}
    HydraulicSolver(net).solve_time_steps(
        lambda t: out.__setitem__(int(t), net.EN_getnodevalue(k, EN_NodeProperty.EN_TANKVOLUME)),
        callback_before_advance=True,
    )
    return out


def test_r3_eps_tankvolume_volgt_epanet(tmp_path):
    inp = _inp(tmp_path, NET_TANK)
    ref = _epanet_tank_volumes(inp)
    assert len(ref) > 9  # EPANET voegt momenten in (controls)
    hm = HydraulicModel(inp, include_pumps=True, mode="eps")
    for t, v in ref.items():
        hm.solve(t)
        assert hm.period()[0] == t
        assert hm.get_tank_volumes()[0] == pytest.approx(v, rel=1e-9)


def test_r3_snapshot_volgt_tank_niet_en_waarschuwt(tmp_path):
    inp = _inp(tmp_path, NET_TANK)
    ref = _epanet_tank_volumes(inp)
    hm = HydraulicModel(inp, include_pumps=True, mode="snapshot")
    # elke snapshot begint bij het beginniveau: de volumes volgen EPANET niet
    afw = []
    for t, v in ref.items():
        hm.solve(t)
        afw.append(abs(hm.get_tank_volumes()[0] - v))
    assert max(afw) > 0.25 * (max(ref.values()) - min(ref.values()))
    assert hm.dynamic_elements() == ["1 tank(s)", "2 control(s)"]
    with pytest.warns(UserWarning, match="snapshot"):
        NzingaFlowSolver(inp, n_species=1, hydraulics="snapshot")


def test_r3_eps_volgt_epanet_kwaliteit(tmp_path):
    inp = _inp(tmp_path, NET_TANK)
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    C0 = np.zeros((s.node_count, 1))
    C0[s.node_index["R1"]] = 10.0
    res = _run(s, 8 * 3600, C0=C0)
    for h in range(2, 9):
        for nm in ("J1", "T1", "J2"):
            assert res[h - 1, s.node_index[nm], 0] == pytest.approx(ref[h * 3600][nm], abs=0.15)


def test_r3_snapshot_wijkt_af_op_tanknetwerk(tmp_path):
    """Waarom 'eps' de standaard is: met losse stappen klopt de tank niet."""
    inp = _inp(tmp_path, NET_TANK)
    ref = _epanet_quality(inp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = NzingaFlowSolver(inp, n_species=1, hydraulics="snapshot")
    C0 = np.zeros((s.node_count, 1))
    C0[s.node_index["R1"]] = 10.0
    res = _run(s, 8 * 3600, C0=C0)
    d = max(abs(res[h - 1, s.node_index["T1"], 0] - ref[h * 3600]["T1"]) for h in range(2, 9))
    assert d > 0.5


def test_r3_ongeldige_modus(tmp_path):
    with pytest.raises(ValueError, match="hydraulics"):
        NzingaFlowSolver(_inp(tmp_path, NET_KLEP), n_species=1, hydraulics="x")
    with pytest.raises(ValueError, match="mode"):
        HydraulicModel(_inp(tmp_path, NET_KLEP), mode="x")


def test_r3_eerder_tijdstip_start_opnieuw(tmp_path):
    inp = _inp(tmp_path, NET_TANK)
    hm = HydraulicModel(inp, include_pumps=True, mode="eps")
    hm.solve(5 * 3600)
    v5 = hm.get_tank_volumes()[0]
    hm.solve(0)
    assert hm.period()[0] == 0
    hm.solve(5 * 3600)
    assert hm.get_tank_volumes()[0] == pytest.approx(v5, rel=1e-9)


# ── R4: verbruik verlaat het net ────────────────────────────────────────────


def _pipe_content(s):
    n = s.segments.n
    vs = np.zeros(len(s.pipe_ids))
    np.add.at(vs, s.segments.pipe[:n], s.segments.volume[:n])
    return vs


def test_r4_leidinginhoud_blijft_LA_bij_verbruik(tmp_path):
    inp = _inp(tmp_path, NET_LIJN)
    s = NzingaFlowSolver(inp, n_species=1, track_mass=True)
    _run(s, 4 * 3600, C0=np.ones((s.node_count, 1)))
    V = s.pipe_length * s.pipe_area
    # vóór de fix: elke knoop gaf zijn verbruik door, de inhoud groeide per knoop
    # (tot meer dan het dubbele). Nu: L·A op hooguit twee segmenten (Q·dt) na.
    flow, _ = s._get_hydraulics()
    np.testing.assert_allclose(_pipe_content(s), V, atol=2.01 * float(flow.max()) * 30.0)
    assert s.mass_balance()["balance_error"][0] < 1e-9


def test_r4_verbruik_telt_als_uitstroom(tmp_path):
    inp = _inp(tmp_path, NET_LIJN)
    s = NzingaFlowSolver(inp, n_species=1, track_mass=True)
    _run(s, 4 * 3600, C0=np.ones((s.node_count, 1)))
    mb = s.mass_balance()
    # vraag 3 x 10 m3/h x gem. patroon 1,25 x 4 h = 150 m3 (C = 1); inhoud ~28 m3 blijft
    assert mb["outflow"][0] == pytest.approx(150.0, rel=0.03)


def test_r4_tankinstroom_volgt_debiet(tmp_path):
    inp = _inp(tmp_path, NET_TANK)
    ref = _epanet_tank_volumes(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    s.set_initial_quality(np.zeros((s.node_count, 1)), dt=30.0)
    ts = sorted(ref)
    orig = s.update_hydraulics
    diffs = []

    def upd(simtime=0):
        if s.next_hydraulic_change() is not None and simtime >= s.next_hydraulic_change():
            # tankvolume uit het tankmodel vlak voor de wissel vs. EPANET op dat moment
            t_ref = max(t for t in ts if t <= simtime)
            diffs.append(abs(float(s._tank_V[0]) - ref[t_ref]) / ref[t_ref])
        orig(simtime=simtime)

    s.update_hydraulics = upd
    EPSRunner(s, qual_dt=30.0, hyd_dt=3600.0, duration=8 * 3600).run(decay_k=[0.0])
    assert diffs and max(diffs) < 0.01


# ── R5: keten van overgeslagen afsluiters ───────────────────────────────────


@pytest.mark.filterwarnings("ignore:Tijdstap instabiliteit")
def test_r5_knopen_achter_overgeslagen_afsluiters(tmp_path):
    inp = _inp(tmp_path, NET_KETEN)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 2 * 3600, qual_dt=60.0)
    for nm in ("J1", "J2", "J3", "J4", "J5"):
        assert res[-1, s.node_index[nm], 0] == pytest.approx(5.0, abs=1e-6), nm


# ── R6: reservoir met bron ───────────────────────────────────────────────────


def test_r6_reservoir_rapporteert_bronconcentratie(tmp_path):
    inp = _inp(tmp_path, NET_BRON)
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 3 * 3600, qual_dt=60.0, record_every=1)
    r = s.node_index["R1"]
    # na stap k (t = k·60 s) geldt het patroon van de stap die op (k-1)·60 begon
    for h, mult in ((0, 1.0), (1, 2.0), (2, 0.5)):
        assert res[h * 60 + 30, r, 0] == pytest.approx(4.0 * mult)
        # EPANET meldt op het eind van het uur de waarde die in dat uur gold
        assert ref[(h + 1) * 3600]["R1"] == pytest.approx(4.0 * mult)
        assert res[(h + 1) * 60 - 1, r, 0] == pytest.approx(4.0 * mult)


# ── R7: stilstand ────────────────────────────────────────────────────────────


def test_r7_stilstaand_debiet_wordt_nul(tmp_path):
    inp = _inp(tmp_path, NET_LIJN)
    hm = HydraulicModel(inp, stagnant_flow=1.0)  # alles onder 1 m3/s
    hm.solve()
    flow, vel, _ = hm.get_hydraulic_state()
    assert np.all(flow == 0.0) and np.all(vel == 0.0)
    assert EPANET_Q_STAGNANT_M3S == pytest.approx(3.1545e-7, rel=1e-3)
    s = NzingaFlowSolver(inp, n_species=1)
    assert s.hyd._stagnant_flow == EPANET_Q_STAGNANT_M3S


# ── R8: afsluiter vlak voor een mengende splitsing ──────────────────────────


def test_r8_afsluiter_voor_splitsing_telt_mee_in_menging(tmp_path):
    inp = _inp(tmp_path, NET_SPLITS)
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 2 * 3600, qual_dt=60.0)
    j9 = res[-1, s.node_index["J9"], 0]
    assert 5.0 < ref[7200]["J9"] < 95.0  # echt een mengsel
    assert j9 == pytest.approx(ref[7200]["J9"], abs=0.05)


# ── R9: wandreactie met pomp ─────────────────────────────────────────────────


def test_r9_wandreactie_met_pomp_blijft_eindig(tmp_path):
    inp = _inp(tmp_path, NET_POMP)
    s = NzingaFlowSolver(inp, n_species=1, k_wall=np.array([1e-6]))
    assert np.all(np.isfinite(s._k_wall_vol))
    assert s._k_wall_vol[s._pump_mask].max() == 0.0
    res = _run(s, 4 * 3600)
    assert 0.0 < res[-1, s.node_index["J2"], 0] <= 5.0


# ── R10: voorbij de duur in het .inp ─────────────────────────────────────────


def test_r10_voorbij_de_inp_duur(tmp_path):
    kort = NET_TANK.replace("Duration 8:00", "Duration 2:00")
    inp_kort = _inp(tmp_path, kort, "kort.inp")
    ref = _epanet_tank_volumes(_inp(tmp_path, NET_TANK, "lang.inp"))
    hm = HydraulicModel(inp_kort, include_pumps=True, mode="eps")
    for t in sorted(ref)[:-1]:
        hm.solve(t)
        assert hm.get_tank_volumes()[0] == pytest.approx(ref[t], rel=1e-9)
    hm.close()  # zet de duur terug
    from epynet.enum import EN_TimeParameter

    assert hm.net.EN_gettimeparam(EN_TimeParameter.EN_DURATION) == 7200


# ── R11: zelfde periode ──────────────────────────────────────────────────────


def test_r11_zelfde_periode_zet_tankvolume_niet_terug(tmp_path):
    inp = _inp(tmp_path, NET_TANK)
    s = NzingaFlowSolver(inp, n_species=1)
    s.set_initial_quality(np.zeros((s.node_count, 1)), dt=60.0)
    v0 = float(s._tank_V[0])
    # hyd_dt = 5 min, EPANET-stap 1 h: tussentijdse update_hydraulics() mogen het
    # tankvolume niet terugzetten naar het begin van de periode
    EPSRunner(s, qual_dt=60.0, hyd_dt=300.0, duration=1800.0).run(decay_k=[0.0])
    assert s.hyd.period()[0] == 0
    assert abs(float(s._tank_V[0]) - v0) > 1.0


# ── R12: mengende doorgaande knoop ───────────────────────────────────────────

# J4 heeft twee instromen (via de korte leiding + afsluiter van R1, en P2 van R2)
# en één uitgang (P3). Water van R1 gaat in één stap door P1 en V1: vóór de fix
# schoot het ongemengd door J4 en bevatte P3 afwisselend 100 en 0.
NET_MENGKNOOP = """[TITLE]
mengende doorgaande knoop
[JUNCTIONS]
 VX 0 0
 J4 0 0
 J5 0 30
[RESERVOIRS]
 R1 50
 R2 50
[PIPES]
 P1 R1 VX 1 150 100 0 Open
 P2 R2 J4 100 150 100 0 Open
 P3 J4 J5 300 150 100 0 Open
[VALVES]
 V1 VX J4 150 TCV 2 0
[QUALITY]
 R1 100
[TIMES]
 Duration 2:00
[OPTIONS]
 Units CMH
 Quality Chemical mg/L
[END]
"""


@pytest.mark.filterwarnings("ignore:Tijdstap instabiliteit")
def test_r12_mengende_knoop_wordt_niet_overgeslagen(tmp_path):
    inp = _inp(tmp_path, NET_MENGKNOOP)
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 2 * 3600, qual_dt=60.0)
    flow, _ = s._get_hydraulics()
    q1, q2 = flow[s.pipe_index["V1"]], flow[s.pipe_index["P2"]]
    meng = 100.0 * q1 / (q1 + q2)
    assert 10.0 < meng < 90.0
    assert ref[7200]["J5"] == pytest.approx(meng, abs=0.01)
    assert res[-1, s.node_index["J5"], 0] == pytest.approx(meng, abs=0.01)
    n = s.segments.n
    in_p3 = s.segments.pipe[:n] == s.pipe_index["P3"]
    np.testing.assert_allclose(s.segments.C[:n][in_p3, 0], meng, atol=0.01)


# ── R5b/R8b: dezelfde netten met een bron die elk uur verandert ─────────────
# Bij een vaste bron verbergt het bijwerken van links zonder lengte bij elke
# hydraulische stap de fout; met een wisselende bron niet.


def _met_bronpatroon(net, duur="4:00"):
    net = net.replace(
        "[QUALITY]\n R1 5\n", "[PATTERNS]\n Q1 1 2 1 2\n[SOURCES]\n R1 CONCEN 5 Q1\n"
    ).replace("[QUALITY]\n R1 100\n", "[PATTERNS]\n Q1 1 0.2 1 0.2\n[SOURCES]\n R1 CONCEN 100 Q1\n")
    net = net.replace(
        "Duration 2:00", f"Duration {duur}\n Hydraulic Timestep 1:00\n Pattern Timestep 1:00"
    )
    return net


@pytest.mark.filterwarnings("ignore:Tijdstap instabiliteit")
def test_r5b_keten_volgt_wisselende_bron(tmp_path):
    inp = _inp(tmp_path, _met_bronpatroon(NET_KETEN))
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 4 * 3600, qual_dt=60.0)
    for h in (2, 3, 4):
        for nm in ("J2", "J3", "J4"):
            assert res[h - 1, s.node_index[nm], 0] == pytest.approx(ref[h * 3600][nm], abs=1e-6)


def test_r8b_splitsing_volgt_wisselende_bron(tmp_path):
    inp = _inp(tmp_path, _met_bronpatroon(NET_SPLITS))
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 4 * 3600, qual_dt=60.0)
    for h in (2, 3, 4):
        assert res[h - 1, s.node_index["J9"], 0] == pytest.approx(ref[h * 3600]["J9"], abs=0.05)


# ── R13: willekeurig net met afsluiter vlak voor een splitsing ──────────────
# Hier gaf de dubbele verwerking van een segment op x = 0 in een afsluiter
# (eerst doorgaand, daarna in dezelfde stap als splitsing) gemiddeld 1,5 mg/L
# afwijking van EPANET (bron 20-150 mg/L); nu ~0,13.

NETWERKEN = __import__("pathlib").Path(__file__).parent / "netwerken"


@pytest.mark.filterwarnings("ignore:Tijdstap instabiliteit")
def test_r13_willekeurig_net_met_afsluiter_volgt_epanet():
    import shutil
    import tempfile

    d = tempfile.mkdtemp()
    inp = shutil.copy(NETWERKEN / "willekeurig_klep_splitsing.inp", d)
    ref = _epanet_quality(inp)
    s = NzingaFlowSolver(inp, n_species=1)
    res = _run(s, 24 * 3600, qual_dt=60.0)
    junc = [i for i, nm in enumerate(s.node_names) if nm.startswith("J")]
    d_abs = [
        abs(res[h - 1, i, 0] - ref[h * 3600][s.node_names[i]]) for h in range(6, 25) for i in junc
    ]
    assert np.mean(d_abs) < 0.3
    assert np.percentile(d_abs, 95) < 0.1
