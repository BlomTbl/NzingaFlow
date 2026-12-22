"""
Referentietest: NzingaFlow tegen de kwaliteitssolver van EPANET zelf.

Zonder reacties (KBULK = KWALL = 0) moeten beide hetzelfde transport geven. De
EPANET-referentie draait met een fijne kwaliteitsstap (10 s); NzingaFlow met
qual_dt = 60 s. Vergeleken wordt de concentratie op de junctions vanaf uur 6
(de opwarmtijd van de begintoestand telt niet mee).

Netwerken
---------
- Net1, Net2: EPANET-voorbeeldnetwerken (tank, pomp met controls, bronnen)
- Net3 met bronnen (River 100, Lake 40): twee bronnen, drie tanks, pompen, menging
- willekeurige netwerken uit netwerkgenerator.maak() met tank, pomp + controls en
  een TCV; die worden halverwege het uur bemonsterd (niet op hydraulische
  momenten, waar de waarde van het mengmoment afhangt)

De drempels zijn gemeten waarden (december 2026) met ruwweg een factor 2-3 marge.
Daarnaast: massabalans sluit, leidinginhoud ≈ L·A, en een ruwe stap (300 s) blijft
binnen een ruimere grens.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("epynet")

from epynet.enum import EN_CountType, EN_InitHydOption, EN_LinkProperty, EN_NodeProperty
from epynet.enum import EN_TimeParameter as TP
from epynet.network import Network

from nzingaflow import NzingaFlowSolver
from nzingaflow.eps import EPSRunner

from .netwerkgenerator import maak

NETWERKEN = Path(__file__).parent / "netwerken"
EPA_QSTEP = 10  # s


def _sec(x) -> int:
    return int(x.total_seconds()) if hasattr(x, "total_seconds") else int(x)


def epanet_referentie(inp: str, elke: int = 1800):
    """EPANET-kwaliteit zonder reacties, elke `elke` s; plus ids, beginkwaliteit, types."""
    net = Network(inp)
    net.EN_settimeparam(TP.EN_QUALSTEP, EPA_QSTEP)
    nl = net.EN_getcount(EN_CountType.EN_LINKCOUNT)
    nn = net.EN_getcount(EN_CountType.EN_NODECOUNT)
    for i in range(1, nl + 1):
        net.EN_setlinkvalue(i, EN_LinkProperty.EN_KBULK, 0.0)
        net.EN_setlinkvalue(i, EN_LinkProperty.EN_KWALL, 0.0)
    for i in range(1, nn + 1):
        if net.EN_getnodetype(i) == 2:
            net.EN_setnodevalue(i, EN_NodeProperty.EN_TANK_KBULK, 0.0)
    ids = [net.EN_getnodeid(i) for i in range(1, nn + 1)]
    init = np.array([net.EN_getnodevalue(i, EN_NodeProperty.EN_INITQUAL) for i in range(1, nn + 1)])
    types = {ids[i - 1]: net.EN_getnodetype(i) for i in range(1, nn + 1)}
    dur = _sec(net.EN_gettimeparam(TP.EN_DURATION))
    hstep = _sec(net.EN_gettimeparam(TP.EN_HYDSTEP))
    net.EN_openH()
    net.EN_solveH()
    net.EN_openQ()
    net.EN_initQ(EN_InitHydOption.EN_NOSAVE)
    E = {}
    while True:
        t = _sec(net.EN_runQ())
        if t % elke == 0:
            E[t] = np.array(net.EN_getnodevalues(EN_NodeProperty.EN_QUALITY))
        if _sec(net.EN_stepQ()) == 0:
            break
    net.EN_closeQ()
    net.EN_closeH()
    return E, ids, init, types, dur, hstep


def nzinga(inp: str, qual_dt: float, ids, init, dur, hstep, elke: int = 1800):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = NzingaFlowSolver(inp, n_species=1, track_mass=True)
        C0 = np.zeros((s.node_count, 1))
        C0[:, 0] = [init[ids.index(n)] for n in s.node_names]
        s.set_initial_quality(C0, dt=qual_dt)
        rec = int(round(elke / qual_dt))
        res = EPSRunner(s, qual_dt=qual_dt, hyd_dt=hstep, duration=dur).run(
            decay_k=[0.0], record_every=rec
        )[:, :, 0]
    return s, res


def verschil(inp: str, qual_dt: float = 60.0, half_uur: bool = False):
    """|NZ − EPANET| op junctions vanaf uur 6 (op het uur, of halverwege het uur)."""
    E, ids, init, types, dur, hstep = epanet_referentie(inp)
    s, res = nzinga(inp, qual_dt, ids, init, dur, hstep)
    col = [ids.index(n) for n in s.node_names]
    junc = [i for i, nm in enumerate(s.node_names) if types[nm] == 0]
    # res[k] = toestand op (k + 1) · 1800 s
    if half_uur:
        tijden = [h * 3600 + 1800 for h in range(6, dur // 3600)]
    else:
        tijden = [h * 3600 for h in range(6, dur // 3600)]
    D = np.array([np.abs(res[t // 1800 - 1] - E[t][col])[junc] for t in tijden])
    return D, s


# ── vaste netwerken ──────────────────────────────────────────────────────────
# (bestand, gemeten gemiddelde / p95 bij qual_dt=60 s, drempel gemiddelde, drempel p95)
VAST = [
    ("net1.inp", 0.0005, 0.002),  # gemeten 0.00023 / 0.00066
    ("net2.inp", 0.006, 0.01),  # gemeten 0.0021 / 0.0031
    ("net3_bronnen.inp", 0.25, 0.7),  # gemeten 0.098 / 0.27
]


def _kopie(bestand: str, tmp_path) -> str:
    """Werk op een kopie: EPANET schrijft een .rpt naast het .inp."""
    doel = tmp_path / bestand
    shutil.copy(NETWERKEN / bestand, doel)
    return str(doel)


@pytest.mark.parametrize("bestand,max_gem,max_p95", VAST)
def test_vast_netwerk_volgt_epanet(bestand, max_gem, max_p95, tmp_path):
    D, s = verschil(_kopie(bestand, tmp_path))
    assert D.mean() < max_gem, f"{bestand}: gemiddeld |NZ-EPA| = {D.mean():.4g}"
    assert np.percentile(D, 95) < max_p95, f"{bestand}: p95 = {np.percentile(D, 95):.4g}"
    mb = s.mass_balance()
    assert mb["balance_error"].max() < 1e-9
    assert abs(mb["mixing"][0]) <= 2e-3 * mb["injected"][0]  # gemeten tot 9e-4 (Net3)


def test_ruwe_stap_blijft_bruikbaar(tmp_path):
    """qual_dt = 300 s op Net3: fronten vervlakken, maar blijft binnen grens (gemeten 0.51)."""
    D, _ = verschil(_kopie("net3_bronnen.inp", tmp_path), qual_dt=300.0)
    assert D.mean() < 1.0


# ── willekeurige netwerken ───────────────────────────────────────────────────
# seed → (tank, pomp, klep) zoals in de fuzzrun: tank = seed%3≠0, pomp = seed%2==0,
# klep = seed%4≠1. Gemeten gemiddelden (qual_dt=60): 2: 0.17, 4: 0.19, 9: 0.38, 10: 0.40.
WILLEKEURIG = [2, 4, 9, 10]


@pytest.mark.parametrize("seed", WILLEKEURIG)
def test_willekeurig_netwerk_volgt_epanet(seed, tmp_path):
    p = tmp_path / f"f{seed}.inp"
    p.write_text(maak(seed, tank=seed % 3 != 0, pomp=seed % 2 == 0, klep=seed % 4 != 1))
    D, s = verschil(str(p), qual_dt=60.0, half_uur=True)
    assert D.mean() < 1.0, f"seed {seed}: gemiddeld |NZ-EPA| = {D.mean():.3f}"
    # concentraties lopen tot 100: de mediaan moet echt klein zijn
    assert np.median(D) < 0.05, f"seed {seed}: mediaan = {np.median(D):.3g}"
    mb = s.mass_balance()
    assert mb["balance_error"].max() < 1e-9
    assert abs(mb["mixing"][0]) <= 2e-3 * mb["injected"][0]
    # leidinginhoud: segmentvolume per leiding ≈ L·A (stilstaande leidingen tellen mee)
    n = s.segments.n
    vs = np.zeros(len(s.pipe_ids))
    np.add.at(vs, s.segments.pipe[:n], s.segments.volume[:n])
    V = s.pipe_length * s.pipe_area
    assert abs(vs.sum() / V.sum() - 1.0) < 0.03
