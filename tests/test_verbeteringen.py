"""
Regressietests voor de verbeteringen na Review 2 (zie CHANGELOG, "Verbeteringen").

V1  Gevectoriseerde splitsing geeft hetzelfde resultaat als de oude splitslus
V2  merge_growth begrenst het aantal segmenten op een dicht raster
V3  Deelstap bij een hydraulische verandering binnen een kwaliteitsstap
V4  SegmentStore.add_many() is gelijk aan k keer add()
V5  Massabalans boekt de mengcorrectie apart ('mixing') en sluit exact
V6  Tijdstapwaarschuwing: geen CFL-waarschuwing zonder wandreacties, wel met
V7  EPSRunner.to_dataframe()
V8  Onbekende knoopnaam: foutmelding met suggesties
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nzingaflow import NzingaFlowSolver
from nzingaflow.eps import EPSRunner
from nzingaflow.segments import SegmentStore

from .gen_grid_network import generate_grid_inp
from .netwerkgenerator import maak


def _init_quality(s: NzingaFlowSolver, waarde: float = 0.0, dt: float = 60.0) -> None:
    s.set_initial_quality(np.full((s.node_count, 1), waarde), dt=dt)


def _fuzz(tmp_path, seed: int) -> str:
    p = tmp_path / f"f{seed}.inp"
    p.write_text(maak(seed, tank=seed % 3 != 0, pomp=seed % 2 == 0, klep=seed % 4 != 1))
    return str(p)


def _run(inp, *, qual_dt=60.0, uren=6, split_loop=False, **run_kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = NzingaFlowSolver(inp, n_species=1, track_mass=True)
        s._split_loop = split_loop
        _init_quality(s, 0.0, qual_dt)
        res = EPSRunner(s, qual_dt=qual_dt, hyd_dt=3600, duration=uren * 3600).run(
            decay_k=[0.0], **run_kw
        )
    return s, res


# ── V1 ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", [2, 6, 9])
def test_v1_gevectoriseerde_splitsing_gelijk_aan_lus(tmp_path, seed):
    inp = _fuzz(tmp_path, seed)
    s_vec, r_vec = _run(inp, merge_growth=None)
    s_lus, r_lus = _run(inp, merge_growth=None, split_loop=True)
    assert np.max(np.abs(r_vec - r_lus)) < 1e-9
    assert s_vec.segments.n == s_lus.segments.n


# ── V2 ───────────────────────────────────────────────────────────────────────


def test_v2_merge_growth_begrenst_segmenten(tmp_path):
    inp = tmp_path / "grid.inp"
    generate_grid_inp(25, str(inp))

    def max_segmenten(mg):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = NzingaFlowSolver(str(inp), n_species=1)
            _init_quality(s, 1.0, 60.0)
            mx = [0]
            orig = s.step

            def stap(**kw):
                c = orig(**kw)
                mx[0] = max(mx[0], s.segments.n)
                return c

            s.step = stap  # type: ignore[method-assign]
            res = EPSRunner(s, qual_dt=60.0, hyd_dt=300, duration=2 * 3600).run(
                decay_k=[0.0], check_cfl=False, merge_growth=mg
            )
        return mx[0], res

    n_zonder, r_zonder = max_segmenten(None)
    n_met, r_met = max_segmenten(2.0)
    # gemeten (25×25, 2 h): ~63 000 zonder, ~11 000 met merge_growth=2
    assert n_zonder > 30_000
    assert n_met < 0.3 * n_zonder
    # samenvoegen behoudt de concentratie (overal 1, geen reacties → overal 1)
    assert np.all(np.isfinite(r_met))
    np.testing.assert_allclose(r_met, 1.0, atol=1e-9)
    np.testing.assert_allclose(r_zonder, 1.0, atol=1e-9)


# ── V3 ───────────────────────────────────────────────────────────────────────


def test_v3_deelstap_bij_hydraulische_verandering(tmp_path):
    """Seed 2 heeft een tank met pompcontrols: met een grove stap (300 s) vallen
    controlmomenten binnen een stap. Splitsen roept update_hydraulics() op die
    momenten aan en verandert dus het resultaat; de massabalans blijft sluiten."""
    inp = _fuzz(tmp_path, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = NzingaFlowSolver(inp, n_species=1, track_mass=True)
        _init_quality(s, 0.0, 300.0)
        momenten = []
        orig = s.update_hydraulics

        def upd(*a, **kw):
            momenten.append(kw.get("simtime", a[0] if a else None))
            return orig(*a, **kw)

        s.update_hydraulics = upd  # type: ignore[method-assign]
        r_split = EPSRunner(s, qual_dt=300.0, hyd_dt=3600, duration=24 * 3600).run(
            decay_k=[0.0], split_at_hydraulic_change=True
        )
    buiten_raster = [t for t in momenten if t is not None and t % 300 != 0]
    assert buiten_raster, "geen deelstap gezet: controls vallen niet binnen een stap"
    assert s.mass_balance()["balance_error"].max() < 1e-9

    _, r_vast = _run(inp, qual_dt=300.0, uren=24, split_at_hydraulic_change=False)
    assert np.max(np.abs(r_split - r_vast)) > 1e-6


# ── V4 ───────────────────────────────────────────────────────────────────────


def test_v4_add_many_gelijk_aan_add():
    rng = np.random.default_rng(1)
    k = 3000  # meer dan de startcapaciteit: _resize() wordt geraakt
    pipe = rng.integers(0, 50, k)
    x = rng.random(k)
    vol = rng.random(k)
    C = rng.random((k, 2))
    a = SegmentStore(n_species=2)
    b = SegmentStore(n_species=2)
    for i in range(k):
        a.add(int(pipe[i]), float(x[i]), float(vol[i]), C[i])
    b.add_many(pipe, x, vol, C)
    b.add_many(pipe[:0], x[:0], vol[:0], C[:0])  # leeg: geen effect
    assert a.n == b.n == k
    for naam in ("pipe", "x", "volume", "C"):
        np.testing.assert_array_equal(getattr(a, naam)[:k], getattr(b, naam)[:k])


# ── V5 ───────────────────────────────────────────────────────────────────────


def test_v5_massabalans_boekt_mengcorrectie(tmp_path):
    inp = _fuzz(tmp_path, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = NzingaFlowSolver(inp, n_species=1, track_mass=True)
        _init_quality(s, 10.0, 30.0)
        EPSRunner(s, qual_dt=30.0, hyd_dt=3600, duration=24 * 3600).run(decay_k=[0.0])
    mb = s.mass_balance()
    assert "mixing" in mb
    assert mb["mixing"][0] != 0.0  # netwerk met mengknopen
    assert abs(mb["mixing"][0]) < 2e-3 * mb["injected"][0]
    assert mb["balance_error"].max() < 1e-9
    s._tracker.reset()
    assert s.mass_balance()["mixing"][0] == 0.0


# ── V6 ───────────────────────────────────────────────────────────────────────

KORTE_LEIDING = """[TITLE]
korte leiding
[JUNCTIONS]
 J1 0 1
 J2 0 1
[RESERVOIRS]
 R1 50
[PIPES]
 P1 R1 J1 100 200 100 0 Open
 P2 J1 J2 2 200 100 0 Open
[QUALITY]
 R1 1
[TIMES]
 Duration 1:00
[OPTIONS]
 Units LPS
 Quality Chemical mg/L
[END]
"""


def test_v6_cfl_alleen_met_wandreacties(tmp_path):
    p = tmp_path / "kort.inp"
    p.write_text(KORTE_LEIDING)
    s = NzingaFlowSolver(str(p), n_species=1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rep = s.check_stability(600.0, decay_k=np.array([0.0]))
    assert not rep["cfl_ok"]
    assert not [x for x in w if "CFL" in str(x.message)]

    s2 = NzingaFlowSolver(str(p), n_species=1, k_wall=np.full((2, 1), 1e-5))
    with pytest.warns(RuntimeWarning, match="CFL.*wandreacties"):
        s2.check_stability(600.0, decay_k=np.array([0.0]))


# ── V7 ───────────────────────────────────────────────────────────────────────


def test_v7_to_dataframe(tmp_path):
    pd = pytest.importorskip("pandas")
    p = tmp_path / "kort.inp"
    p.write_text(KORTE_LEIDING)
    s = NzingaFlowSolver(str(p), n_species=1)
    _init_quality(s, 0.0, 60.0)
    r = EPSRunner(s, qual_dt=60.0, hyd_dt=3600, duration=3600)
    res = r.run(decay_k=[0.0], record_every=10)
    df = r.to_dataframe(res, nodes=["J2", "J1"], unit="min")
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["J2", "J1"]
    np.testing.assert_allclose(df.index.to_numpy(), r.time_axis("min"))
    np.testing.assert_array_equal(df["J2"].to_numpy(), res[:, s.node_index["J2"], 0])
    assert df.index.name == "tijd [min]"
    with pytest.raises(KeyError, match="Bedoelde je"):
        r.to_dataframe(res, nodes=["J3"])
    with pytest.raises(ValueError):
        r.to_dataframe(res[:, :, 0])
    with pytest.raises(IndexError):
        r.to_dataframe(res, species=1)


# ── V8 ───────────────────────────────────────────────────────────────────────


def test_v8_onbekende_knoop_met_suggestie(tmp_path):
    p = tmp_path / "kort.inp"
    p.write_text(KORTE_LEIDING)
    s = NzingaFlowSolver(str(p), n_species=1)
    with pytest.raises(KeyError, match="Bedoelde je: 'J1'"):
        s.inject("j1", [1.0], 1.0)
    with pytest.raises(KeyError, match="set_source_quality"):
        s.set_source_quality("XYZ", [1.0])
