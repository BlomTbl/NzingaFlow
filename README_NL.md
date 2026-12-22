🇳🇱 [Nederlands](README_NL.md) &nbsp;|&nbsp; 🇬🇧 [English](README.md)
# NzingaFlow

**Lagrangian Transport Kwaliteitssimulator voor EPANET-netwerken**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/numpy-%E2%89%A51.24-orange)](https://numpy.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.3.1-informational)](CHANGELOG_NL.md)

NzingaFlow simuleert waterchemische kwaliteit in drinkwaterdistributienetwerken via de **Lagrangian Transport Approach (LTA)**. Stoffen reizen als discrete segmenten mee met de waterstroming — zonder de numerieke diffusie van Euleriaanse methoden. Alle kernberekeningen zijn volledig gevectoriseerd met NumPy en optioneel versneld met Numba JIT-compilatie.

---

## Inhoudsopgave

- [Kenmerken](#kenmerken)
- [Installatie](#installatie)
- [Snelstart](#snelstart)
- [Architectuur](#architectuur)
- [API-referentie](#api-referentie)
  - [NzingaFlowSolver](#nzingaflowsolver)
  - [EPSRunner](#epsrunner)
  - [HydraulicModel](#hydraulicmodel)
  - [SegmentStore](#segmentstore)
  - [LTA-kernfuncties](#lta-kernfuncties)
  - [GeochemSolver & SpeciesMap](#geochemsolver--speciesmap)
    - [PhreeqSolutionMode](#phreeqsolutionmode-oplossingnummer-modus)
  - [MsxReactionSystem](#msxreactionsystem)
  - [MsxSimulation & MsxNativeLib](#msxsimulation--msxnativelib)
  - [Stabiliteitsfuncties](#stabiliteitsfuncties)
  - [Hydraulica: tijdsimulatie of momentopnamen](#hydraulica-tijdsimulatie-of-momentopnamen)
  - [Stroomrichting-deadband en externe instroom](#stroomrichting-deadband-en-externe-instroom)
  - [merge\_segments](#merge_segments)
- [Geavanceerd gebruik](#geavanceerd-gebruik)
- [Wandreacties](#wandreacties)
- [Zo krijg je betrouwbare resultaten](#zo-krijg-je-betrouwbare-resultaten)
- [Veelgestelde vragen](#veelgestelde-vragen)
- [Woordenlijst](#woordenlijst)

---

## Kenmerken

- **Vectorized LTA-solver** — geen Python-lussen over segmenten; alle berekeningen via NumPy
- **Numba JIT-kernels** — optionele versnelling via `pip install numba` (ongeveer 4–9× per kernel, 1,4–1,9× voor een volledige tijdstap; zie Prestatiecijfers)
- **Multi-species** — meerdere stoffen simultaan in één `C`-matrix `(n_segmenten × n_stoffen)`
- **Gecombineerd verval** — bulk- en wandverval samengevoegd in één geheugenpass (`combined_decay_multi`)
- **Wandreacties** — twee-film-model per leiding met drieregime Sherwood-correlatie (v1.1.0)
- **Temperatuurcorrectie** — Arrhenius/Hayduk-Laudie correctie op D_mol en k_wall (v1.1.0)
- **Lekkagemodellering** — proportioneel volumeverlies per segment zonder contaminantinstroom (v1.1.0)
- **MSX-reactiesysteem** — EPANET-MSX 2.0-compatibele multi-species reactielaag (v1.1.0)
- **MSX native library bridge** — directe ctypes-koppeling met `libepanetmsx`; laadt `.msx`-bestanden ongewijzigd (v1.2.0; meegeleverde binaries sinds v1.2.2)
- **Afsluiters en pompen in het transport** — PRV, PSV, PBV, TCV, FCV, GPV, PCV en pompen laten water door (elementen zonder lengte, binnen dezelfde tijdstap gepasseerd); gesloten exemplaren blokkeren. Standaard aan (`include_valves=True`, `include_pumps=True`)
- **Tanks** — massabehoudend CSTR-model met impliciet Euler (onvoorwaardelijk stabiel); tanks nemen aankomende segmenten op en geven water als nieuwe segmenten af aan hun uitgaande leidingen. `FIFO` of `LIFO` in `[MIXING]` bewaart de tankinhoud als parcels (oudste of nieuwste water gaat eerst uit); `2COMP` valt met een waarschuwing terug op `MIXED`
- **Extended Period Simulation (EPS)** — volgt de tijdsimulatie van EPANET zelf (`hydraulics='eps'`): tankniveaus lopen door en controls schakelen zoals in EPANET; de hydraulica wordt elke `hyd_dt` én op de eigen momenten van EPANET bijgewerkt
- **Volledige geochemie** — optionele PhreeqPython/PHREEQC-integratie
- **CFL-stabiliteitscontrole** — automatische waarschuwing en `recommended_dt()`
- **Massabalansregistratie** — via `MassBalanceTracker` (opt-in)
- **Flow reversal** — detectie en correcte segmentspiegeling
- **Pre-allocated buffers** — geen heap-allocaties in de hot-path
- **CSR pipe-index** — gesorteerde leidingindex in `SegmentStore`, opgebouwd met een snelle sortering voor (bijna) gesorteerde stores (zelfde volgorde als `np.lexsort`); `merge_segments()` markeert hem daarna als ongeldig, dus hij wordt bij elke merge opnieuw opgebouwd

### Prestatiecijfers

| Operatie | Grootte | Zonder Numba | Met Numba | Versnelling |
|---|---|---|---|---|
| `combined_decay_multi()` | 5.000 segs, 200 leidingen, 2 stoffen | ~58 µs | ~10 µs | 4–6× |
| `advect()` | 5.000 segs | ~16 µs | ~4 µs | ~4× |
| `node_mixing_multi()` | 5.000 segs, 150 knopen, 10% bereikt een knoop | ~52 µs | ~6 µs | 7–9× |
| `merge_segments()` | 5.000 segs, 200 leidingen, 2 stoffen, gesorteerde store, niets samen te voegen | ~285 µs | ~185 µs | 1,5–1,6× |
| **Volledige tijdstap** | 5.000 segs, keten van 200 leidingen, 2 stoffen | **~350 µs** | **~235 µs** | **1,4–1,9×** |

Andere scenario's: `node_mixing_multi()` waarbij alle segmenten een knoop bereiken ~165 → ~22 µs; de keten `advect` + verval + exit + menging ~158 → ~25 µs (6–7×); `merge_segments()` met alles samenvoegbaar ~1.410 → ~750 µs (1,7–1,9×); `merge_segments()` op een store in willekeurige volgorde (slechtste geval) ~630 → ~490 µs (1,1–1,3×); volledige tijdstap op een dicht 10×10-grid (181 leidingen, elke knoop splitst) ~530 → ~370 µs (1,3–1,5×).

*Numba versnelt de afzonderlijke kernels ongeveer 4–9×, maar `merge_segments()` en een volledige tijdstap slechts ongeveer 1,4–1,9×: wat daar overblijft is vooral NumPy-kopieer- en gatherwerk rond de Numba-kernels en bookkeeping in Python, die Numba niet versnelt. De leidingsortering in `merge_segments()` heeft een snel pad voor een (bijna) gesorteerde store (ongeveer 30 µs in plaats van ongeveer 500 µs voor `np.lexsort`) en geeft exact dezelfde volgorde. `combined_decay_multi()` is ongeveer 1,8× (NumPy) en ongeveer 2× (Numba, 1,3–2,8× tussen runs) sneller dan aparte bulk- en wandaanroepen.*

*Gemeten met `benchmarks/bench_kernels.py` (mediaan van drie runs; kernels: mediaan van 7 reeksen; volledige tijdstap: gemiddelde over 500 stappen, inclusief de merge-stap die elke 10e stap draait) op een gedeelde cloud-VM met 1 vCPU, Python 3.12, NumPy 2.4 en Numba 0.68. De absolute tijden varieerden op die VM ongeveer ±30% tussen runs en meer dan 1,5× tussen sessies; de versnellingsfactoren zijn stabieler. Draai `python benchmarks/bench_kernels.py --compare` op je eigen hardware voordat je absolute cijfers noemt.*

---

## Installatie

NzingaFlow en EPYnetDTD zijn privé-pakketten. Je hebt leestoegang nodig tot beide GitHub-repositories, via een SSH-sleutel of een token.

**Stap 1 — EPYnetDTD (verplicht, eerst installeren).** NzingaFlow heeft `epynet >= 2.0` nodig (met `epynet.solver`). Die versie staat niet op PyPI (daar bestaat alleen `epynet <= 1.1`, dat niet werkt), dus installeer haar uit de privé-repository:

```bash
pip install "epynet @ git+ssh://git@github.com/<org>/epynet.git@v2.0.0"
python -c "import epynet.solver"   # moet zonder fout lopen
```

Zonder deze stap geeft `import nzingaflow` een ImportError met deze uitleg.

In CI of op een machine zonder SSH-sleutel: gebruik HTTPS met een token dat de repository mag lezen: `pip install "epynet @ git+https://<token>@github.com/<org>/epynet.git@v2.0.0"`. Zet in de `requirements.txt` of `pyproject.toml` van je eigen project dezelfde directe verwijzing (`epynet @ git+…@v2.0.0`) vóór `nzingaflow`; alleen `epynet>=2.0` is via PyPI niet op te lossen.

**Stap 2 — NzingaFlow.**

### Vanuit een GitHub-release (aanbevolen)

Elke release heeft een wheel voor Linux x86-64 en een voor Windows x86-64. Download de wheel met de GitHub CLI en installeer hem:

```bash
gh release download vX.Y.Z --repo <org>/nzingaflow --pattern "*linux_x86_64.whl"
pip install ./nzingaflow-*-linux_x86_64.whl
```

Op Windows gebruik je `--pattern "*win_amd64.whl"` en installeer je dat bestand. Er is nog geen macOS-wheel, omdat de EPANET-MSX-bibliotheken voor macOS niet zijn meegeleverd (zie `nzingaflow/lib/README.txt`). Op macOS installeer je vanuit de broncode; de MSX-brug is dan niet beschikbaar totdat je de bibliotheek zelf bouwt.

### Vanuit broncode

```bash
git clone git@github.com:<org>/nzingaflow.git
cd nzingaflow
pip install -e ".[dev]"
```

Optionele extra's: `[numba]` (JIT-compilatie), `[geochem]` (PhreeqPython), `[msx]` (SciPy, voor de MSX-solvers `rk45`/`radau`), `[pandas]` (`to_dataframe()`) en `[all]` (alles).

Controles die CI bij elke push draait (dezelfde commando's werken lokaal):

```bash
ruff check nzingaflow tests benchmarks
ruff format --check nzingaflow tests benchmarks
mypy nzingaflow
pytest
```

> **Vereisten:** Python ≥ 3.10, NumPy ≥ 1.24, epynet ≥ 2.0 (zie stap 1)

---

## Snelstart

### Eenvoudige simulatie (één stof)

```python
import numpy as np
from nzingaflow import NzingaFlowSolver, EPSRunner

# R1 wordt hieronder via inject_schedule gevoed; zet de automatische voeding uit
# [SOURCES] uit, anders wordt R1 dubbel gevoed (zie Automatische reservoirbronnen).
solver = NzingaFlowSolver("netwerk.inp", n_species=1, auto_reservoir_sources=False)

# Optioneel: Numba JIT-compilatie triggeren vóór de simulatie (~1 s eenmalig)
solver.warmup_numba()

runner = EPSRunner(
    solver,
    qual_dt=5.0,       # kwaliteitstijdstap [s]
    hyd_dt=300.0,      # hydraulica-update interval [s]
    duration=86400.0,  # simulatieduur [s]
)

results = runner.run(
    decay_k=np.array([0.0003]),           # bulkvervalconstante [1/s]
    inject_schedule={
        "R1": [(0, 86400, np.array([1.0]))]  # 1 mg/L gedurende 24 uur
    },
    verbose=True,
)
# results.shape == (n_stappen, node_count, 1)
df = runner.to_dataframe(results)   # pandas: rijen = tijd [h], kolommen = knopen
```

### Multi-species

```python
solver = NzingaFlowSolver("netwerk.inp", n_species=2, auto_reservoir_sources=False)  # R1 wordt via inject_schedule gevoed, dus geen automatische reservoirvoeding
solver.warmup_numba()   # optioneel: JIT-compilatie triggeren vóór simulatie
runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)

results = runner.run(
    decay_k=np.array([0.0003, 0.0]),     # chloor vervalt; tracer conservatief
    inject_schedule={
        "R1": [(0, 86400, np.array([1.0, 100.0]))]
    },
)
# results[:, :, 0]  →  chloor per knoop per tijdstap
# results[:, :, 1]  →  tracer per knoop per tijdstap
```

### Met wandreacties

```python
n_pipes = len(solver.pipe_ids)
k_wall = np.full((n_pipes, 1), 1e-5)    # [m/s] — uniform over alle leidingen

solver = NzingaFlowSolver("netwerk.inp", n_species=1, k_wall=k_wall)
solver.warmup_numba()   # optioneel: JIT-compilatie triggeren vóór simulatie
```

### Met temperatuurcorrectie en lekkage (nieuw in v1.1.0)

```python
solver = NzingaFlowSolver(
    "netwerk.inp",
    n_species=1,
    k_wall=np.full((n_pipes, 1), 1e-5),
    temperature=12.0,          # [°C] — activeert Arrhenius/Hayduk-Laudie correctie
    leakage_fraction=0.12,     # 12% leidingverlies (typisch voor distributienetwerken)
)
solver.warmup_numba()   # optioneel: JIT-compilatie triggeren vóór simulatie
```

### Met MSX multi-species reacties (nieuw in v1.1.0)

```python
from nzingaflow.msx import chloramine_decay_msx

rxn = chloramine_decay_msx(k_f=2.5e-4, k_ox=5e-5, solver='ros2')

solver = NzingaFlowSolver(
    "netwerk.inp",
    n_species=len(rxn.bulk_species),  # 3: HOCl, NH3, NH2Cl
    geochem=rxn,
)
solver.warmup_numba()   # optioneel: JIT-compilatie triggeren vóór simulatie
runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)
results = runner.run(decay_k=np.zeros(3))
```

### Met de EPANET-MSX native bibliotheek (nieuw in v1.2.0; meegeleverde binaries sinds v1.2.2)

Gebruik dit als u een bestaand `.msx`-bestand wilt uitvoeren via de officiële MSX C-solver,
zonder reactie-expressies in Python te herschrijven.

```python
from nzingaflow import MsxSimulation, run_msx

# Eenvoudigste gebruik: alles in één aanroep
result = run_msx("netwerk.inp", "netwerk.msx")
df = result.to_dataframe("CL2", element="node")   # DataFrame: tijd [h] × knoopnamen

# Meer controle via context-manager
with MsxSimulation("netwerk.inp", "netwerk.msx") as sim:
    state = sim.load()
    print([s.name for s in state.bulk_species()])

    sim.update_initial_quality(node_values={"R1": {"CL2": 1.0}})
    sim.configure_source("R1", "CL2", kind="CONCEN", level=1.0)

    result = sim.run()

print(result.time_hours())                   # tijdas [h]
print(result.node_concentrations("CL2"))     # array (T × N)
```

> Native bibliotheek (`libepanetmsx`/`epanet2`) wordt meegeleverd in `nzingaflow/lib/` — Linux x86-64 en
> Windows x86-64 bijgesloten. macOS is (nog) niet meegebouwd; bouw zelf via EPANETMSX's `CMakeLists.txt`.

### Met geochemie (PhreeqPython)

```python
from nzingaflow import NzingaFlowSolver, EPSRunner
from nzingaflow.geochemistry import full_water_chemistry

geo = full_water_chemistry()
solver = NzingaFlowSolver("netwerk.inp", n_species=6, geochem=geo)
solver.warmup_numba()   # optioneel: JIT-compilatie triggeren vóór simulatie
runner = EPSRunner(solver, qual_dt=10.0, hyd_dt=300.0, duration=86400.0)

# Stoffen: [Cl2, pH, Alk, Ca, Fe, Mn]
results = runner.run(
    decay_k=np.zeros(6),
    inject_schedule={
        "R1": [(0, 86400, np.array([1.0, 7.5, 2.5, 60.0, 0.1, 0.05]))]
    },
)
```

---

## Architectuur

### LTA-principe

Elke tijdstap `dt` doorloopt de solver de volgende fasen:

```
1. Gecombineerd verval  C *= combined_exp[pipe]   waarbij combined_exp[p,s] = exp(-(k_bulk[s] + k_wall_vol[p,s]) * dt)
2. Advectie             x += v[pipe] * dt
3. Exit-detectie        x >= L[pipe]  →  segment verlaat leiding
4. Knoopmenging         debietgewogen  →  node_C (n_knopen × n_stoffen)
5. Tankmodel            MIXED: massabehoudend CSTR (impliciet Euler), tanktoestand (V, M) bijgewerkt  →  node_C bijgewerkt;
                         FIFO/LIFO: aankomende segmenten sluiten aan in een parcelrij, uitstroom van voren (FIFO) of achteren (LIFO)
6. Pipe-routing         vectorized: doorgaande knopen in één pass; splitsingen in kleine lus;
                        afstand voorbij het leidingeinde (overshoot) gaat als tijd mee over opeenvolgende
                        doorgaande knopen binnen dezelfde stap (een segment kan meerdere korte leidingen per stap passeren)
6b. Tankafgifte         tankwater gaat als nieuwe segmenten op x = 0 de uitgaande leidingen in  (volume = Q·dt, C = C_tank)
7. Merging              aangrenzende segs met |ΔC| < tol  →  samengevoegd (elke merge_interval stappen)
```

Stappen 1–4 worden uitgevoerd door Numba JIT-kernels als Numba is geïnstalleerd, zonder tussenliggende array-allocaties.

### Modulaire opbouw

![Afhankelijkheden tussen de modules van nzingaflow](nzingaflow/documentation/module-afhankelijkheden.svg)

*Doorgetrokken pijlen: imports in de code (allemaal binnen functies, dus ze worden pas bij gebruik geladen). Gestippelde pijlen: een object dat je zelf meegeeft, zonder import (`EPSRunner(solver, ...)` en `NzingaFlowSolver(..., geochem=...)`). `parse_inp.py` wordt door geen enkele module geïmporteerd en alleen in tests gebruikt. `scipy` en `pandas` zijn alleen nodig voor de solvers `rk45`/`radau` en voor `to_dataframe()`.*

| Module | Klasse / Functie | Verantwoordelijkheid |
|---|---|---|
| `solver.py` | `NzingaFlowSolver` | Volledige LTA-solver; koppeling van alle onderdelen |
| `eps.py` | `EPSRunner` | EPS-tijdlus, injectie, voortgang |
| `hydraulics.py` | `HydraulicModel` | EPANET-koppeling via epynet |
| `segments.py` | `SegmentStore` | Structure-of-Arrays opslag + CSR pipe-index |
| `lta.py` | `combined_decay_multi`, `advect`, … | Vectorized kernberekeningen met Numba JIT |
| `merging.py` | `merge_segments` | Parallel-reductie segmentmerging met Numba JIT |
| `stability.py` | `recommended_dt`, `MassBalanceTracker` | CFL-controle en massabalans |
| `geochemistry.py` | `GeochemSolver`, `SpeciesMap` | PhreeqPython-integratie |
| `msx.py` | `MsxReactionSystem` | Pure-Python MSX reactielaag: ODE-solvers + expressieparser (v1.1.0) |
| `msxlibrary.py` | `MsxSimulation`, `MsxNativeLib` | Directe ctypes-brug naar `libepanetmsx` (EPANET-MSX 2.0); laadt `.msx`-bestanden ongewijzigd; native libs meegeleverd (v1.2.2) |
| `units.py` | `length_to_m`, `volume_to_m3`, … | EPANET-eenhedenconversies (debiet, diameter, snelheid, leidinglengte, tankvolume) en -enums, gedeeld door `hydraulics.py`, `parse_inp.py` en `solver.py` |
| `network_sources.py` | `reservoir_sources`, `junction_sources`, `pattern_timing` | Leest reservoir- en junction-bronnen, hun patronen en patroontiming uit het geladen epynet-netwerk (vervangt het vroegere `inp_sources.py`) |
| `parse_inp.py` | `load_from_epynet`, `parse_inp` | Laadt een netwerk uit epynet, of leest een `.inp`-bestand rechtstreeks (knoop- en leidingtypen, EPANET-eenheidsconversies) |
| `locale_guard.py` | (bijeffect bij import) | Forceert de C-locale bij elke PHREEQC-aanroep, zodat het decimaalteken altijd `.` is; wordt eenmaal bij het importeren van het pakket geladen |

### SegmentStore (Structure-of-Arrays)

```
pipe   [int32,   capacity]          pipe-index per segment
x      [float64, capacity]          positie langs leiding [m]
C      [float64, capacity × n_sp]   concentraties per stof
volume [float64, capacity]          segmentvolume [m³]
n                                   aantal actieve segmenten
```

Pre-allocatie vermijdt heap-allocaties tijdens de simulatie. Capaciteitsoverschrijding triggert automatische verdubbeling via een `on_resize`-callback die alle solver-buffers synchroon houdt. Een lazy CSR pipe-index (`build_csr()`) cachet de per-leiding gesorteerde volgorde voor `merge_segments`; de lexsort wordt overgeslagen zolang de index geldig is.

---

## API-referentie

### NzingaFlowSolver

```python
NzingaFlowSolver(
    inp_path:         str,
    n_species:        int   = 1,
    capacity:         int   = 200_000,
    k_wall:           ndarray | None = None,   # (n_pipes, n_species) of (n_species,) [m/s]
    D_mol:            float = 1.3e-9,          # moleculaire diffusiviteit [m²/s]
    nu:               float = 1e-6,            # kinematische viscositeit [m²/s]
    track_mass:       bool  = False,
    geochem                 = None,            # GeochemSolver of MsxReactionSystem instantie
    temperature:      float | None = None,     # watertemperatuur [°C] (v1.1.0)
    leakage_fraction: float = 0.0,             # fractioneel leidingverlies (v1.1.0)
    wall_mode:        str   = 'two_film',      # 'two_film' of 'direct' (v1.1.0)
    include_valves:   bool  = True,            # afsluiters in transporttopologie (tot en met 1.3.1 was False standaard)
    skip_short_valves: bool = True,            # open korte afsluiters/pompen binnen de stap passeren
    cache_links:      bool  = False,           # link-gegevens in het hydraulische model cachen
    reversal_deadband: float = 1e-5,           # dode zone voor stroomrichting [m³/s], zie hieronder
    auto_reservoir_sources: bool = True,       # reservoirs voeden uit [SOURCES]/beginkwaliteit
    include_pumps:    bool  = True,            # pompen in transporttopologie
    hydraulics:       str   = 'eps',           # 'eps' (tijdsimulatie EPANET) of 'snapshot'
    stagnant_flow:    float | None = None,     # [m³/s]; None = Q_STAGNANT van EPANET, 0 = uit
)
```

**Parameters**

| Parameter | Type | Omschrijving |
|---|---|---|
| `inp_path` | `str` | Pad naar EPANET `.inp` bestand |
| `n_species` | `int` | Aantal te simuleren chemische stoffen |
| `capacity` | `int` | Initiële SegmentStore-capaciteit (auto-resize) |
| `k_wall` | `ndarray \| None` | Wandreactiesnelheid [m/s]; `None` = geen wandreacties |
| `D_mol` | `float` | Moleculaire diffusiviteit [m²/s] |
| `nu` | `float` | Kinematische viscositeit [m²/s] |
| `track_mass` | `bool` | Activeer massabalansregistratie |
| `geochem` | `GeochemSolver \| MsxReactionSystem \| None` | Vervangt eerste-orde bulkverval door volledige geochemie of MSX-reacties |
| `temperature` | `float \| None` | Watertemperatuur [°C]. Activeert Arrhenius-correctie op D_mol (`Ea≈17 kJ/mol`) en θ=1.047-correctie op k_wall (Rossman 2000). `None` = Rossman 1994-compatibel (geen correctie). *(v1.1.0)* |
| `leakage_fraction` | `float` | Fractie van leidingdebiet dat lekt (0.0–1.0). Elk segment verliest per tijdstap proportioneel volume; concentratie blijft constant. Typisch 0.05–0.20 voor distributienetwerken. *(v1.1.0)* |
| `wall_mode` | `str` | `'two_film'` (standaard): EPANET-compatibel serieschakeling `k_eff = k_f·k_w/(k_f+k_w)`. `'direct'`: k_wall is al k_eff — gebruik als k_wall uit directe kalibratie komt. *(v1.1.0)* |
| `include_valves` | `bool` | Bij `True` (standaard) worden afsluiters (PRV, PSV, PBV, FCV, TCV, GPV, PCV) opgenomen in de transporttopologie. Met `False` stopt het transport bij elke afsluiter: water dat een afsluiter zou passeren, komt er niet door. Tot en met 1.3.1 was `False` de standaard. |
| `skip_short_valves` | `bool` | Open afsluiters en draaiende pompen die korter zijn dan de afstand die water in één stap aflegt (`L < v·dt`) worden binnen dezelfde stap gepasseerd. Niet bij een splitsing of een mengende knoop (twee of meer instromen): het water wacht dan één stap en wordt daar gemengd. Gesloten afsluiters en pompen blokkeren. |
| `include_pumps` | `bool` | Bij `True` (standaard) gaan pompen mee in de transporttopologie, als element zonder lengte; een gesloten pomp blokkeert. Met `False` stopt het transport bij elke pomp (tot en met 1.3.1 het enige gedrag). |
| `hydraulics` | `str` | `'eps'` (standaard): de tijdsimulatie van EPANET. `'snapshot'`: elk tijdstip los vanaf de begincondities (tot en met 1.3.1); waarschuwt bij netwerken met tanks of controls. Zie [Hydraulica](#hydraulica-tijdsimulatie-of-momentopnamen). |
| `stagnant_flow` | `float \| None` | Debiet [m³/s] waaronder een link stilstaat (geen transport, geen gewicht in de menging). `None` = de waarde van EPANET (≈ 3,15e-7 m³/s); `0` = uit. |
| `cache_links` | `bool` | Link-gegevens in het hydraulische model cachen (zie `HydraulicModel`). Standaard `False`. |
| `reversal_deadband` | `float` | Dode zone voor stroomrichting [m³/s]: leidingen met een debiet onder deze waarde behouden hun vorige richting. Standaard `1e-5`; `0` schakelt uit. Zie [Stroomrichting-deadband](#stroomrichting-deadband-en-externe-instroom). |
| `auto_reservoir_sources` | `bool` | Bij `True` (standaard) worden reservoirs met head > 0 automatisch gevoed vanuit `[SOURCES]`. Zet op `False` als je reservoirs al met `inject()` voedt. Zie [Automatische reservoirbronnen](#automatische-reservoirbronnen) |

**Methoden**

| Methode | Retourtype | Omschrijving |
|---|---|---|
| `step(dt, decay_k, merge_interval=10, merge_tol=1e-6, check_cfl=False, merge_span=1.0, merge_growth=2.0)` | `ndarray (node_count, n_species)` | Voer één kwaliteitstijdstap uit. `merge_growth`: ook samenvoegen zodra het aantal segmenten sinds de vorige samenvoeging met deze factor is gegroeid (`None` = uit) |
| `update_hydraulics(simtime=0)` | `None` | Hydraulische toestand op `simtime` (bij `hydraulics='eps'`: de EPANET-periode waarin het valt); detecteert flow reversals en herbouwt routing-caches. Binnen dezelfde periode verandert er niets |
| `next_hydraulic_change()` | `float \| None` | Einde van de huidige hydraulische periode van EPANET [s] (`hydraulics='eps'`); `EPSRunner` werkt daar de hydraulica bij |
| `set_initial_quality(node_quality, simtime=0, dt=None)` | `None` | Vul elke leiding met één segment met de concentraties van de upstream knoop (zoals EPANET-MSX `[QUALITY]`) en initialiseer tanks vanuit hun knoopconcentratie. Met `track_mass=True` wordt de beginmassa als injectie geboekt. `dt` [s] (kwaliteitstijdstap) verdeelt elke leiding in segmenten van ongeveer v·dt, zodat het beginwater op de juiste tijden aankomt; zonder `dt` blijft één segment per leiding (met waarschuwing). Aanroepen vóór `EPSRunner.run()` |
| `warmup_numba()` | `None` | Trigger Numba JIT-compilatie vóór de simulatie (eenmalig aanroepen na init) |
| `inject(node_uid, C_vector, volume)` | `None` | Injecteer vanuit knoop, proportioneel over uitgaande leidingen |
| `inject_pipe(pipe_uid, C_vector, volume, x=0.0)` | `None` | Injecteer direct in leiding op positie `x` [m] |
| `booster_inject(node_uid, C_set, flow_frac=1.0)` | `None` | Stel concentratie vast op uitgaande leidingen |
| `check_stability(dt, decay_k, warn=True)` | `dict` | CFL + reactie-stabiliteitscheck; waarschuwt alleen voor CFL bij wandreacties (zie Veelgestelde vragen) |
| `recommended_dt(decay_k)` | `float` | Maximale stabiele tijdstap [s] |
| `mass_balance()` | `dict \| None` | Massabalansrapport incl. tankmassa, lekkage en de mengcorrectie (vereist `track_mass=True`) |
| `geochem_report(C_vec)` | `dict` | LSI, verzadigingsindices, pH (vereist `geochem`) |

**Attributen**

| Attribuut | Type | Omschrijving |
|---|---|---|
| `node_count` | `int` | Aantal knooppunten |
| `n_species` | `int` | Aantal stoffen |
| `node_index` | `dict[str, int]` | Naam → 0-based index |
| `pipe_index` | `dict[str, int]` | EPANET-naam → pipe-index |
| `node_names` | `list[str]` | Knoopnamen in index-volgorde |
| `pipe_ids` | `list[str]` | Leidingnamen in index-volgorde |
| `pipe_length` | `ndarray (n_pipes,)` | Leidinglengtes [m] |
| `pipe_area` | `ndarray (n_pipes,)` | Dwarsdoorsneden [m²] |
| `segments` | `SegmentStore` | Actieve segmenten |

---

### EPSRunner

```python
EPSRunner(
    solver:   NzingaFlowSolver,
    qual_dt:  float,   # kwaliteitstijdstap [s]
    hyd_dt:   float,   # hydraulica-update interval [s]
    duration: float,   # totale simulatieduur [s]
)
```

Bij `hydraulics='eps'` wordt de hydraulica ook op de eigen momenten van EPANET bijgewerkt (tank vol of leeg, schakelende control), bij de eerste kwaliteitsstap op of na dat moment. Een `hyd_dt` kleiner dan de hydraulische stap van EPANET kan geen kwaad: een update binnen dezelfde periode verandert niets.

#### `EPSRunner.run()`

```python
run(
    decay_k,                            # (n_species,) bulk [1/s]
    inject_schedule:  dict  = None,     # {knoop: [(t_start, t_end, C_vec), ...]}
    inject_fn:        callable = None,  # dynamische injectie-callback
    booster_schedule: dict  = None,     # {knoop: [(t_start, t_end, C_set), ...]}
    mass_schedule:    dict  = None,     # {knoop: [(t_start, t_end, massaflux_vec), ...]} MASS-bron [massa/s]
    merge_interval:   int   = 10,
    merge_tol:        float = 1e-6,
    merge_rel_tol:    float = 0.0,      # relatieve merge-tolerantie (0 = uit)
    check_cfl:        bool  = True,
    verbose:          bool  = False,
    record_every:     int   = 1,        # bewaar elke n-de kwaliteitsstap
    merge_span:       float | None = 1.0,  # None = geen spanbeperking
    merge_growth:     float | None = 2.0,  # samenvoegen als het aantal segmenten verdubbeld is (None = uit)
    split_at_hydraulic_change: bool = True,  # stap splitsen bij een hydraulische verandering erbinnen
) -> ndarray  # shape: (n_stappen // record_every, node_count, n_species)
```

**Segmentgroei: `merge_growth`.** Op dichte rasters met veel splitsingen kan het aantal segmenten per stap sneller groeien dan `merge_interval` bijhoudt. Met `merge_growth=2.0` voegt de solver ook samen zodra het aantal sinds de vorige samenvoeging is verdubbeld (ondergrens: 1000 segmenten). Op een raster van 70×70 (4.901 knopen, 9.661 leidingen, 4 uur bij 60 s) daalde het maximum van 1,73 miljoen naar 45.000 segmenten en de rekentijd van 53 s naar 3–4 s, met ongewijzigde resultaten op Net1/2/3 en een echt netwerk van 228 knopen.

**Deelstappen: `split_at_hydraulic_change`.** Met `hydraulics='eps'` heeft EPANET eigen momenten (tank vol/leeg, controls). Valt er een strikt binnen een kwaliteitsstap, dan wordt de stap daar gesplitst: eerst tot dat moment, dan `update_hydraulics()`, dan de rest. Bij `qual_dt=300` daalde het gemiddelde verschil met EPANET op Net3 daarmee van 0,65 naar 0,50.

**Geheugen: `record_every`.** Standaard bewaart `run()` de knoopconcentraties na elke kwaliteitsstap: `n_stappen × node_count × n_species × 8` byte. Bij een kleine `qual_dt` is dat het grootste deel van het geheugen (24 uur bij 10 s op een netwerk van 27.000 knopen: 1,9 GB). `record_every=int(3600 / qual_dt)` bewaart alleen uurwaarden, en `time_axis()` volgt. Op dat netwerk waren de bewaarde waarden identiek, de rekentijd gelijk, en daalde het piekgeheugen van 2081 naar 334 MB. Stappen die geen volledig interval vormen worden niet bewaard.

**Kwaliteitsstap en merging (één netwerk).** Op één netwerk (26.893 knopen, 24 uur, één CPU) verbeterde een kleinere `qual_dt` de overeenstemming met EPANET (gedraaid met een stap van 60 s) meer dan welke merge-instelling ook. Gemiddelde fout na 24 uur:

| Merge-instellingen | `qual_dt` | Rekentijd | Fout (mg/L) |
|---|---|---|---|
| standaard | 300 s | 190 s | 2,46 |
| standaard | 60 s | 274 s | 1,34 |
| standaard | 30 s | 429 s | 0,71 |
| `merge_rel_tol=0.005, merge_span=None, merge_interval=5` | 30 s | 187 s | 1,10 |
| idem | 15 s | 271 s | 0,69 |
| idem | 10 s | 313 s | 0,59 |

Bij dezelfde stap is de standaard nauwkeuriger en de relatieve merge goedkoper (ongeveer 40 tot 55 % minder tijd, 3 tot 4 keer minder segmenten). Bij gelijke rekentijd was de relatieve merge met een kleinere stap in het gemeten bereik nauwkeuriger. Dit is één netwerk en één machine; de standaardwaarden zijn niet gewijzigd. Zie `benchmark_joure/RESULTATEN_EPYNET.md`.

**`inject_schedule` formaat**

```python
inject_schedule = {
    "R1": [
        (0,    3600,  np.array([1.0])),   # 1 mg/L in eerste uur
        (3600, 86400, np.array([0.5])),   # 0.5 mg/L daarna
    ]
}
```

**`inject_fn` callback**

```python
def mijn_injectie(t: float, solver: NzingaFlowSolver):
    if t < 1800:
        solver.inject("R1", [1.0], volume=0.05)

results = runner.run(decay_k=..., inject_fn=mijn_injectie)
```

> `inject_fn` heeft voorrang op `inject_schedule` als beide zijn opgegeven.

#### `EPSRunner.time_axis()`

```python
t_uur = runner.time_axis(unit="h")   # "s", "min" of "h"
```

`results[i]` is de toestand *na* kwaliteitstijdstap `i` en hoort dus bij `t = (i + 1)·qual_dt`: de as begint bij `qual_dt`, niet bij 0. Het aantal stappen is `floor(duration / qual_dt)`, berekend met een kleine tolerantie zodat floating-point-ruis (`0.3 / 0.1 = 2.9999…`) geen stap kost.

#### `EPSRunner.to_dataframe()`

```python
df = runner.to_dataframe(results, species=0, nodes=None, unit="h")
```

Een pandas DataFrame van één stof: rijen zijn `time_axis(unit)` (indexnaam `tijd [h]`), kolommen zijn knoopnamen (alle, of die in `nodes`). Geef het resultaat van de laatste `run()` mee. Vereist pandas (`pip install nzingaflow[pandas]`).

---

### HydraulicModel

Lage-niveau EPANET-koppeling via epynet. Normaliter intern aangemaakt door `NzingaFlowSolver`.

```python
HydraulicModel(inp_path: str, include_pumps: bool = False, include_valves: bool = False,
               cache_links: bool = False, reversal_deadband: float = 1e-5,
               mode: str = 'snapshot', stagnant_flow: float = 0.0)
```

| Methode | Omschrijving |
|---|---|
| `solve(simtime=0)` | `mode='snapshot'`: stationaire toestand op `simtime` vanaf de begincondities; gememoïseerd. `mode='eps'`: zet de tijdsimulatie van EPANET door tot de periode waarin `simtime` valt (een eerder tijdstip start opnieuw bij 0). Geeft `True` als de toestand veranderde |
| `period()` | `(begin, einde)` [s] van de huidige hydraulische periode (`mode='eps'`); `einde` is het volgende moment van EPANET, `None` aan het einde |
| `get_tank_volumes()` | Tankvolumes [m³] op het begin van de periode, direct na het oplossen gelezen |
| `get_closed_mask()` | Afsluiters en pompen met status CLOSED, direct na het oplossen gelezen |
| `get_pump_mask()` / `get_valve_mask()` | Welke links pompen / afsluiters zijn |
| `dynamic_elements()` | Waardoor een tijdstip van de vorige afhangt, bijv. `['3 tank(s)', '6 control(s)']` |
| `close()` | Sluit de onderliggende EPANET-hydraulicasessie (`EN_closeH`). Idempotent; een volgende `solve()` heropent deze automatisch |
| `get_topology()` | Retourneert `(pipe_start, pipe_end, pipe_length, pipe_area, node_count, pipe_ids, node_names)` — gecached; `pipe_length` in m (omgerekend vanuit ft bij US-debieteenheden) |
| `get_topology_with_reversal()` | Topologie met pipe_start/end gecorrigeerd voor stroomrichting |
| `get_hydraulic_state()` | Retourneert `(flow [m³/s], velocity [m/s], reversed_mask)` — altijd SI |
| `summary()` | Diagnostisch overzicht als string |

**Sessiebeheer**

`HydraulicModel` houdt de EPANET-hydraulicasessie (`EN_openH`) tussen `solve()`-aanroepen open voor de performance. Roep `close()` aan als je klaar bent met het model (bv. aan het einde van een EPS-run), of gebruik het als context manager:

```python
with HydraulicModel("netwerk.inp") as hm:
    hm.solve()
    ...
# hm.close() wordt automatisch aangeroepen
```

---

### SegmentStore

Structure-of-Arrays opslag met vaste pre-allocatie.

```python
SegmentStore(capacity: int = 100_000, n_species: int = 1)
```

| Attribuut / Methode | Omschrijving |
|---|---|
| `pipe[:n]` | `ndarray (capacity,) int32` — pipe-index per segment |
| `x[:n]` | `ndarray (capacity,) float64` — positie langs leiding [m] |
| `C[:n]` | `ndarray (capacity, n_species) float64` — concentraties |
| `volume[:n]` | `ndarray (capacity,) float64` — segmentvolume [m³] |
| `n` | `int` — aantal actieve segmenten |
| `add(pipe, x, volume, C_vector)` | Voeg segment toe; auto-resize bij capaciteitsoverschrijding |
| `remove(indices)` | Verwijder via swap-with-last in O(1) |
| `build_csr(n_pipes)` | Bouw of retourneer gecachede CSR pipe-index `(pipe_order, pipe_ptr)` |
| `pipe_a`, `x_a`, `C_a`, `volume_a` | Properties die views `[:n]` retourneren |
| `on_resize` | Callback `(new_capacity) → None`; aangeroepen bij capaciteitsverdubbeling |

---

### LTA-kernfuncties

Alle functies in `lta.py` zijn volledig gevectoriseerd met NumPy en JIT-gecompileerd met Numba indien beschikbaar.

```python
from nzingaflow.lta import (
    combined_decay_multi,   # bulk + wandverval gecombineerd in één pass  ← gebruik dit
    build_combined_exp,     # bereken gecombineerde vervalfactoren
    bulk_first_order_multi, # alleen bulkverval
    wall_first_order_multi, # alleen wandverval
    compute_wall_k,
    advect,
    exit_detect,
    node_mixing_multi,
    tank_step_implicit,
    warmup_numba,           # JIT-compilatie triggeren
    USE_NUMBA,              # True als Numba beschikbaar is
)
```

| Functie | Handtekening | Omschrijving |
|---|---|---|
| `build_combined_exp` | `(k_bulk, k_wall_vol, dt, n_pipes) → (n_pipes, n_species)` | Bereken `exp(-(k_bulk + k_wall_vol) * dt)`; eenmalig per hydraulica-update of dt-wijziging |
| `combined_decay_multi` | `(C, pipe, combined_exp, n=None) → None` | `C *= combined_exp[pipe]` in-place; één geheugenpass voor bulk- én wandverval |
| `bulk_first_order_multi` | `(C, k_vec, dt, n=None) → None` | `C *= exp(-k_vec * dt)` in-place; broadcasting over segmenten |
| `wall_first_order_multi` | `(C, pipe, k_wall, dt, n=None) → None` | Wandverval per segment in-place |
| `compute_wall_k` | `(diam, velocity, k_w, D_mol, nu, pipe_length=None, temperature=None) → (n_pipes, n_species) [1/s]` | Volumetrische wandreactiesnelheid via twee-film-model |
| `advect` | `(x, pipe, velocity, dt, n=None) → None` | `x += velocity[pipe] * dt` in-place |
| `exit_detect` | `(x, pipe, pipe_length, exit_mask, n=None) → int` | Vul `exit_mask` in-place; retourneert aantal exiterende segmenten |
| `node_mixing_multi` | `(exit_mask, pipe, C, flow, pipe_end, node_count, out=None, wC_buf=None, node_flow_buf=None, n=None) → ndarray` | Debietgewogen menging; geen allocaties als pre-allocated buffers worden meegegeven |
| `tank_step_implicit` | `(C_tank, Q_in, C_in, Q_out, V_tank, k_b, dt) → None` | CSTR impliciet Euler in-place: `C_new = (C + Q_in·C_in/V·dt) / (1 + (Q_in/V + k_b)·dt)`. `Q_out` heeft geen invloed op C (blijft in de signatuur voor compatibiliteit); `V_tank` wordt begrensd op ≥ 1e-9 m³. De tankstap van de solver zelf is een massabehoudende variant (zie Architectuur) |
| `warmup_numba` | `(n_species=1) → None` | Trigger JIT-compilatie; eenmalig aanroepen na aanmaken van de solver |

> **Prestatietip:** gebruik `combined_decay_multi` samen met `build_combined_exp` in plaats van aparte `bulk_first_order_multi` + `wall_first_order_multi` aanroepen. Dit halveert het aantal geheugenpassages over `C` en elimineert de `exp()`-berekening per tijdstap.

---

### GeochemSolver & SpeciesMap

PhreeqPython-integratie die eerste-orde bulkverval vervangt door volledige PHREEQC-geochemie.

> Vereist: de extra `geochem` (zie Installatie) of `pip install phreeqpython`

#### SpeciesMap

```python
SpeciesMap(
    species_names: list[str],         # leesbare namen
    phreeqc_names: list[str | None],  # PHREEQC-elementnaam; None = geen koppeling
    units:         list[str],         # "mg/L", "mol/L", "meq/L", "mmol/L"
    is_pH:         list[bool] = [],   # True als stof de pH-waarde is
)
```

Voorbeeld:

```python
smap = SpeciesMap(
    species_names=["Cl2",  "pH",  "Alk"],
    phreeqc_names=["Cl",   None,  "Alk"],
    units        =["mg/L", "",    "meq/L"],
    is_pH        =[False,  True,  False],
)
```

**Eenheden en PHREEQC.** PHREEQC rekent per kg water. NzingaFlow schrijft daarom elke concentratie per kg water naar PHREEQC (`mg/L` wordt `mmol/kgw` via de molmassatabel in `GeochemSolver._MOLAR_MASS`, `meq/L` wordt `meq/kgw`) en leest hem op dezelfde manier terug, zodat een ronde door PHREEQC precies teruggeeft wat erin ging. In de praktijk wordt "mg/L" in de soortenvector behandeld als mg per kg water (circa 0,03 tot 0,3 % anders dan mg per liter oplossing). Alkaliniteit wordt teruggelezen uit PHREEQC's eigen `ALK`, die ionparen en hydroxocomplexen meeneemt (bijvoorbeeld bij ijzer en mangaan). Eerdere versies rekenden bij het invoeren per liter om en bij het terugschrijven per kg, waardoor het water bij elke stap wegdreef (in één test 73 % alkaliniteit en 1,7 % calcium na 60 stappen); zie de changelog.

Ondersteunde PHREEQC-elementen: `Cl`, `Ca`, `Mg`, `Na`, `K`, `Fe`, `Mn`, `N(5)` (NO₃), `N(3)` (NO₂), `N(-3)` (NH₄), `Alk`, `C(4)` (TIC/CO₂), `S(6)` (SO₄), `P` (fosfaat).

#### GeochemSolver

```python
GeochemSolver(
    species_map:         SpeciesMap,
    background_solution: dict | None = None,
    kinetics_script:     str  | None = None,   # PHREEQC KINETICS-blok
    equilibrium_phases:  dict | None = None,   # {fase: (SI_doel, hoeveelheid)}
    reaction_script:     str  | None = None,   # vrij PHREEQC-script (geavanceerd)
    db_path:             str  | None = None,   # pad naar .dat database
    batch_size:          int  = 500,
    min_C_threshold:     float = 1e-9,
)
```

| Methode | Omschrijving |
|---|---|
| `apply_geochemistry(store, dt, pipe_diam=None, pipe_vel=None)` | Vervangt `combined_decay_multi()`; PHREEQC-reacties per segment in batches |
| `apply_mixing(node_C, node_flow, dt)` | Geochemisch evenwicht na knoopmenging (pH-correctie) |
| `make_injection_solution(C_vector)` | Zet concentratieprofiel om naar PHREEQC-oplossingsdict |
| `langelier_index(C_vec)` | LSI voor CaCO₃ (> 0 = aankorsting, < 0 = corrosief) |
| `saturation_indices(C_vec)` | Verzadigingsindices voor Calcite, Dolomite, Goethite, e.a. |
| `reset()` | Reset PHREEQC-instantie bij herstart simulatie |

#### Voorgeconfigureerde recepten

```python
from nzingaflow.geochemistry import chlorine_decay_geochem, full_water_chemistry

# Chloor + pH (n_species=2)
geo = chlorine_decay_geochem(k_bulk_per_day=0.5)

# Chloor, pH, alkaliniteit, calcium, ijzer, mangaan (n_species=6)
geo = full_water_chemistry()
```

#### PhreeqSolutionMode (oplossingnummer-modus)

Alternatief voor `GeochemSolver`. In plaats van concentraties als floats in
de C-matrix op te slaan, draagt elk segment een PHREEQC-oplossingnummer in
een parallelle array (`sol_ids`); menging gaat via `pp.mix_solutions()`,
wat thermodynamisch exact is (correcte pH-buffering en carbonaatevenwicht
na menging van twee waters), i.p.v. `GeochemSolver`'s lineaire
concentratiemenging. Gebruik dit wanneer exacte pH na menging cruciaal is,
of wanneer downstream code direct PHREEQC-oplossingsobjecten nodig heeft
(bijv. Victoria-stijl workflows). Ongeveer 2× trager dan `GeochemSolver`;
PHREEQC-geheugen groeit met het aantal unieke oplossingen, roep dus
`garbage_collect()` zelf aan: `NzingaFlowSolver.step()` voert de automatische opruiming niet uit (`auto_gc_interval`
werkt alleen binnen `apply_geochemistry()` als er een `kinetics_fn` is). Geef oplossingen die je zelf aan segmenten koppelt (bijv. een
bronoplossing voor `inject()`) mee in `keep`; het water in FIFO/LIFO-tanks wordt automatisch beschermd. `MIXED`-tanks geven water af
met de achtergrondoplossing; FIFO/LIFO-tanks met de oplossing van het parcel dat vertrekt.

```python
PhreeqSolutionMode(
    pp,                                 # gedeelde phreeqpython.PhreeqPython-instantie
    auto_gc_interval:  int       = 100, # 0 = uitgeschakeld
    background_number: int | None = None,  # fallback-oplossing voor nieuwe segmenten
)
```

| Methode | Omschrijving |
|---|---|
| `fill(store, solution_number)` | Initialiseer alle actieve segmenten met elk een eigen kopie van de bronoplossing |
| `apply_geochemistry(store, dt, kinetics_fn=None, pipe_diam=None, pipe_vel=None)` | Voer `kinetics_fn(sol, dt) -> sol_out` uit voor elk actief segment |
| `apply_mixing(node_C, node_flow, dt, node_inflows=None)` | Knoopmenging via `pp.mix_solutions()`. `node_inflows` (per knoop een lijst van `(oplossingnummer, fractie)`-paren) is vereist — `NzingaFlowSolver.step()` bouwt dit automatisch op wanneer `geochem` een `sol_ids`-attribuut heeft; zonder `node_inflows` doet deze aanroep niets |
| `new_segment_solution(node_idx)` | Oplossingnummer voor een nieuw segment dat vanuit `node_idx` vertrekt, op basis van de laatste `apply_mixing()` |
| `on_segment_added(idx, sol_num=None)` | Registreer het oplossingnummer voor een segment dat net op positie `idx` aan de store is toegevoegd |
| `mirror_removal(indices, n_before)` | Spiegel de swap-with-last van `SegmentStore.remove()` op `sol_ids` — roep aan met dezelfde `indices` en de `n` van de store *vóór* `remove()` |
| `copy_solution(sol_num)` | Onafhankelijke PHREEQC-kopie van een oplossing — nodig wanneer één segment opsplitst in meerdere |
| `get_solution(store, seg_idx)` | PhreeqPython-oplossingsobject voor één segment |
| `get_conc(store, element, units='mg/L')` | Concentraties voor alle actieve segmenten als NumPy-array |
| `garbage_collect(store, keep=None)` | Verwijder PHREEQC-oplossingen die niet meer door enig actief segment worden gerefereerd. `keep` moet oplossingen bevatten die je zelf aan segmenten koppelt; parcels van FIFO/LIFO-tanks worden automatisch beschermd |
| `register_protected(provider)` | Registreer een callable die oplossingnummers teruggeeft die `garbage_collect()` moet behouden (de solver doet dit voor zijn tankparcels) |

Gebruik via `NzingaFlowSolver(..., geochem=psm)`: `step()` herkent deze
modus (aan de aanwezigheid van `sol_ids`) en verzorgt de bovenstaande
boekhouding automatisch — het bouwt `node_inflows` op uit de segmenten die
elke knoop bereiken, en houdt `sol_ids` synchroon bij het verwijderen van
segmenten op eindknopen en het toevoegen ervan bij splitsingen. Eén
beperking: periodieke segment-merging (`merge_segments`, elke
`merge_interval` stappen) wordt in deze modus overgeslagen, omdat die geen
`sol_ids`-remap-hook heeft en de array anders stilzwijgend zou
desynchroniseren.

```python
import phreeqpython
from nzingaflow.geochemistry import PhreeqSolutionMode
from nzingaflow.solver import NzingaFlowSolver

pp = phreeqpython.PhreeqPython()
bg = pp.add_solution({'temp': '15', 'pH': '7.5', 'units': 'mol/L',
                      'Ca': '1e-3', 'Cl': '2e-3', 'Alkalinity': '2.5e-3'})

psm = PhreeqSolutionMode(pp, background_number=bg.number)
solver = NzingaFlowSolver('netwerk.inp', n_species=1, geochem=psm)
psm.fill(solver.segments, bg.number)

for _ in range(n_stappen):
    solver.step(dt=5.0, decay_k=[0.0])   # apply_geochemistry + apply_mixing lopen intern

sol = psm.get_solution(solver.segments, seg_idx=42)
print(sol.pH, sol.total_element('Ca'))
```

---

### MsxReactionSystem

MSX-compatibele multi-species reactielaag die de vier EPANET-MSX 2.0 concepten implementeert: `RATE`, `EQUIL`, `FORMULA` en oppervlaktesoorten (`WALL`). Geef een `MsxReactionSystem`-instantie mee als `geochem`-argument aan `NzingaFlowSolver`.

> Vereist: geen extra afhankelijkheid (scipy nodig voor de `rk45`/`radau`-solvers: `pip install nzingaflow[msx]`)

```python
from nzingaflow.msx import MsxReactionSystem

rxn = MsxReactionSystem(
    bulk_species,          # lijst van bulk-soortsnamen
    wall_species=[],       # lijst van wandgebonden soortsnamen
    params={},             # {naam: waarde} reactieparameters
    pipe_rates={},         # {soort: expressie} in leidingen
    pipe_equil={},         # EQUIL-expressies in leidingen (optioneel)
    pipe_formulas={},      # {soort: expressie} afgeleide variabelen
    tank_rates={},         # {soort: expressie} in tanks
    tank_formulas={},      # FORMULA-expressies in tanks (optioneel)
    solver='rk4',          # 'euler', 'rk4', 'ros2' (stijf, geen scipy), 'rk45', 'radau'
    rtol=1e-3,             # relatieve tolerantie voor adaptieve solvers
    atol=1e-6,             # absolute tolerantie voor adaptieve solvers
)
```

**Expressienotatie**

| Symbool | Omschrijving |
|---|---|
| Soortnaam | Bulkconcentratie, bijv. `Cl2`, `NH3` |
| Parameternaam | Scalaire constante, bijv. `k1`, `BFmax` |
| `Av` | Leidingoppervlak per volume [m²/m³] = 4/D — automatisch beschikbaar |
| `t` | Gesimuleerde tijd [s] |

**Numerieke solvers**

| Solver | Type | scipy nodig | Aanbevolen voor |
|---|---|---|---|
| `euler` | Expliciet, 1e orde | Nee | Snel; alleen niet-stijve systemen |
| `rk4` | Expliciet, 4e orde | Nee | Standaard voor de meeste systemen |
| `ros2` | Rosenbrock 2(1), adaptief | **Nee** | **Stijve systemen** (chloramine, biofilm) |
| `rk45` | Adaptief RK45 | Ja | Niet-stijf; variabele stapgrootte |
| `radau` | Impliciet Radau IIA | Ja | Stijf (legacy; gebruik `ros2`) |

**Expressie-parser:** string-expressies worden gecompileerd via een ingebouwde tokenizer/evaluator gebaseerd op EPANET-MSX `mathexpr.c` (Rossman/Shang/Uber — US EPA NRMRL). Geen sympy of eval() nodig. Compile-time validatie geeft `ValueError` bij onbekende variabelenamen.

**Wandsoorten**

Wandsoorten (bijv. biofilm `BF`) zijn gebonden aan de leidingwand en bewegen niet mee met het water. Ze koppelen aan bulksoorten via `RATE`-expressies met `Av`. Elk segment draagt zijn eigen wandconcentratie, geïnitialiseerd op nul.

```python
rxn = MsxReactionSystem(
    bulk_species = ['Cl2', 'NH3', 'NH2Cl'],
    wall_species = ['BF'],
    params       = {'k1': 1.5e-4, 'k2': 3e-3, 'k4': 0.01,
                    'k3': 1e-3, 'k5': 0.005, 'BFmax': 100.0},
    pipe_rates   = {
        'Cl2':   '-k1 * Cl2 * NH3 - k2 * Cl2 * BF * Av',
        'NH3':   '-k1 * Cl2 * NH3',
        'NH2Cl': 'k1 * Cl2 * NH3 - k3 * NH2Cl',
        'BF':    'k4 * NH2Cl * (BFmax - BF) - k5 * BF',
    },
    tank_rates   = {
        'Cl2':   '-k1 * Cl2 * NH3',
        'NH3':   '-k1 * Cl2 * NH3',
        'NH2Cl': 'k1 * Cl2 * NH3 - k3 * NH2Cl',
    },
    solver = 'rk4',
)
```

**Methoden**

| Methode | Omschrijving |
|---|---|
| `apply_geochemistry(store, dt, pipe_diam, pipe_vel)` | Integreer reacties voor alle segmenten; vervangt `combined_decay_multi()` |
| `apply_mixing(node_C, node_flow, dt)` | Integreer tankreacties na knoopmenging |
| `get_wall_concentrations()` | Retourneer huidige wandconcentratie-array `(n_segmenten, n_wandsoorten)` |
| `set_wall_concentrations(C_wall)` | Overschrijf wandconcentraties (bijv. voor warm-start) |
| `set_pipe_param(pipe_idx, **kwargs)` | Overschrijf parameters voor één leiding |
| `reset()` | Reset wandconcentraties naar nul |

**Kant-en-klare MSX-modellen**

```python
from nzingaflow.msx import (
    chloramine_decay_msx,    # HOCl + NH3 → NH2Cl (Vikesland 2001); stoffen: [HOCl, NH3, NH2Cl]
    chlorine_nom_msx,        # Cl2 + NOM bulk/wand; stoffen: [Cl2, NOM]
    arsenic_oxidation_msx,   # AS3→AS5, wandadsorptie (Zhang 2004); stoffen: [AS3, AS5, NH2CL] + wand [AS5s]
)

rxn = chloramine_decay_msx(k_f=2.5e-4, k_ox=5e-5, solver='ros2')
rxn = chlorine_nom_msx(k_bulk=3e-4, k_wall=1e-5, solver='rk4')
rxn = arsenic_oxidation_msx(Ka=10.0, Kb=0.1, K1=5.0, K2=1.0, Smax=50.0, solver='radau')
```

---

### MsxSimulation & MsxNativeLib

Directe koppeling met de officiële EPANET-MSX C-bibliotheek via ctypes. Drie lagen boven de `MSX_*` C-API (EPANET-MSX 2.0).

> Native bibliotheek (`libepanetmsx`/`epanet2`) wordt meegeleverd in `nzingaflow/lib/` —
> Linux x86-64 en Windows x86-64 bijgesloten. Voor macOS: bouw zelf via de `CMakeLists.txt`
> uit [github.com/USEPA/EPANETMSX](https://github.com/USEPA/EPANETMSX) (ondersteunt Linux/macOS/Windows).

#### `MsxSimulation` — orchestrator (laag 3)

```python
MsxSimulation(
    inp_path:  str,           # pad naar EPANET .inp bestand
    msx_path:  str,           # pad naar EPANET-MSX .msx bestand
    lib_path:  str | None = None,  # expliciet pad naar libepanetmsx; None = auto-detectie
    strict:    bool = True,   # gooit MsxError bij niet-nul retourwaarden
)
```

**Methoden**

| Methode | Retourtype | Omschrijving |
|---|---|---|
| `load()` | `MsxNetworkState` | Open het MSX-bestand en bouw een volledig netwerk-snapshot op |
| `run(save_to_file=False, hyd_file=None)` | `MsxSimulationResult` | Voer volledige simulatie uit; optioneel via eerder opgeslagen hydraulicabestand |
| `update_initial_quality(node_values=None, link_values=None)` | `None` | Pas beginconcentraties aan vóór `run()`: `{naam: {stof: waarde}}` |
| `configure_source(node_name, species_name, kind, level, pattern_name=None)` | `None` | Stel bron in; `kind` = `'CONCEN'`, `'MASS'`, `'SETPOINT'`, `'FLOWPACED'` of `'NOSOURCE'` |
| `update_constant(name, value)` | `None` | Wijzig een named constant in het .msx-bestand |
| `add_time_pattern(name, multipliers)` | `None` | Voeg een nieuw tijdpatroon toe met de gegeven vermenigvuldigers |
| `close()` | `None` | Sluit de bibliotheek en geef geheugen vrij |

**Context-manager**

```python
with MsxSimulation("netwerk.inp", "netwerk.msx") as sim:
    state = sim.load()
    result = sim.run()
# sim.close() wordt automatisch aangeroepen
```

#### `MsxSimulationResult`

```python
result.time_s                        # ndarray — tijdstempels [s]
result.time_hours()                  # ndarray — tijdstempels [h]
result.node_quality                  # ndarray (T, N, S) — knoopconcentraties
result.link_quality                  # ndarray (T, L, S) — leidingconcentraties
result.node_names                    # list[str]
result.link_names                    # list[str]
result.species                       # list[MsxSpecies]

result.node_concentrations("CL2")   # ndarray (T, N) — één stof uit node_quality
result.link_concentrations("CL2")   # ndarray (T, L) — één stof uit link_quality
result.to_dataframe("CL2", element="node")  # pandas DataFrame: index=tijd_h, kolommen=knoopnamen
```

#### `MsxNetworkState`

Snapshot van het netwerk na `load()`. Bevat stoffen, constanten, bronnen en patronen.

```python
state.species               # list[MsxSpecies]
state.constants             # dict[str, float]
state.sources               # list[MsxSourceRecord]
state.node_initq            # ndarray (N, S) — initiële kwaliteit knopen
state.link_initq            # ndarray (L, S) — initiële kwaliteit leidingen
state.patterns              # dict[int, list[float]]

state.species_by_name("CL2")   # → MsxSpecies
state.bulk_species()            # → list[MsxSpecies]
state.wall_species()            # → list[MsxSpecies]
```

#### `MsxNativeLib` — ctypes-wrapper (laag 1)

Voor gevorderd gebruik: directe toegang tot alle `MSX_*` C-functies.

```python
from nzingaflow import MsxNativeLib

lib = MsxNativeLib(lib_path=None, strict=True)
lib.open("netwerk.msx")
lib.solve_hydraulics()
lib.solve_quality()

n_sp = lib.object_count(3)               # ObjectType.SPECIES = 3
name = lib.object_id(3, 1)              # naam van stof 1
conc = lib.concentration(0, 1, 1)       # NODE=0, knoop 1, stof 1

lib.set_constant(idx, waarde)
lib.set_initial_quality(obj_type, idx, sp_idx, waarde)
lib.set_source(knoop, stof, type, niveau, patroon)
lib.close()
```

#### Keuzehulp: `msx.py` of `msxlibrary.py`?

| Situatie | Aanbevolen module |
|---|---|
| Reactievergelijkingen zelf schrijven in Python | `msx.py` — `MsxReactionSystem` |
| Bestaand `.msx`-bestand hergebruiken | `msxlibrary.py` — `MsxSimulation` |
| Geen native bibliotheek beschikbaar | `msx.py` (geen afhankelijkheid) |
| MSX-C-solver moet tijdintegratie verzorgen | `msxlibrary.py` |
| Koppeling met `NzingaFlowSolver` via `geochem=` | `msx.py` — `MsxReactionSystem` |
| Standalone MSX-simulatie zonder LTA | `msxlibrary.py` — `run_msx()` |

---

### Hydraulica: tijdsimulatie of momentopnamen

`NzingaFlowSolver(hydraulics='eps')` (standaard sinds deze versie) volgt de tijdsimulatie van EPANET zelf. `update_hydraulics(t)` (en dus `EPSRunner`) zet de EPANET-klok door tot de hydraulische periode waarin `t` valt. Tankniveaus lopen door en simple en rule-based controls schakelen precies zoals in EPANET. EPANET voegt extra momenten in als een tank vol of leeg raakt of een control schakelt; `EPSRunner` werkt de hydraulica ook op die momenten bij (`solver.next_hydraulic_change()`), naast elke `hyd_dt`. Een aanroep binnen dezelfde periode verandert niets, dus het tankvolume van het tankmodel wordt niet teruggezet. Een tijdstip vóór de huidige periode start de simulatie opnieuw bij 0. Een run die langer is dan de duur in het `.inp` verlengt `EN_DURATION`; `close()` zet die terug.

`hydraulics='snapshot'` is het gedrag tot en met 1.3.1: elk tijdstip wordt los opgelost als stationaire toestand met de patroonstart verschoven naar `t`. Elke aanroep begint opnieuw bij de begin-tankniveaus en beginstatussen uit het `.inp`, en tijdgestuurde controls schuiven niet mee. Dat is exact voor netwerken **zonder tanks en controls**. Voor andere netwerken waarschuwt de solver, omdat de resultaten dan niet kloppen: op Net3 (3 tanks, 2 pompen, 6 controls) week een merkstof dan gemiddeld 60 mg/L af van EPANET bij bronnen van 40–100 mg/L.

Gemeten tegen EPANET (kwaliteitsstap 10 s, conservatieve merkstof, NzingaFlow `qual_dt=60` s, gemiddelde absolute afwijking op de junctions, uur 6 tot het einde):

| Netwerk | 1.3.1 (`include_valves=True`) | nu | EPANET-gemiddelde |
|---|---|---|---|
| Net1 (1 tank, 1 pomp, 2 controls) | 0,49 | 0,0002 | 0,99 |
| Net2 (1 tank, bron op een junction) | 0,027 | 0,002 | 0,56 |
| Net3 (3 tanks, 2 pompen, 6 controls) | 60,3 | 0,20 | 61,3 |
| FRL-10 (32 afsluiters, geen tanks) | 0,025 | 0,002 | 0,58 |

Links met `|Q|` onder `stagnant_flow` (standaard de drempel van EPANET zelf, 0,005 gpm ≈ 3,15e-7 m³/s) gelden als stilstaand: geen transport en geen gewicht in de knoopmenging, zoals in EPANET.

### Stroomrichting-deadband en externe instroom

Leidingen waarvan de stroming kleiner is dan `reversal_deadband` [m³/s] behouden hun vorige stroomrichting. Zonder dit draait bijna stilstaand water bij elke hydraulische stap om, en worden de segmenten dan telkens gespiegeld. De standaard `1e-5` m³/s is de waarde die het beste overeenkwam met EPANET op `wst.inp`. Zet `reversal_deadband=0` om het vorige gedrag terug te krijgen.

`merge_span` (argument van `step()`, standaard `1.0`) beperkt het samenvoegen: aangrenzende segmenten worden alleen samengevoegd als hun positiespreiding hooguit `merge_span · v · dt` is. Met `None` wordt die controle uitgeschakeld.

`set_source_quality(node_uid, C_vector)` stelt de concentratie in van water dat via een externe instroom een knoop binnenkomt (een junction met een negatieve vraag, bijvoorbeeld `J7` in `pulse4.inp`). De standaard is 0. De instelling geldt tot de volgende aanroep. Reservoirs worden niet beïnvloed; zie *Automatische reservoirbronnen* hieronder.

### Automatische reservoirbronnen

Standaard (`auto_reservoir_sources=True`) voedt de solver elk reservoir met een head boven 0 automatisch:

- Met een `[SOURCES]`-regel van het type `CONCEN` heeft het reservoirwater concentratie `sterkte × patroon(t)`.
- Zonder bron houdt het reservoir zijn beginkwaliteit (uit `set_initial_quality`), zoals EPANET.
- Het volume is het uitgaande debiet van het reservoir × de kwaliteitstijdstap. Reservoirs met head 0 zijn uitgeschakeld en worden overgeslagen.

### Junctions met negatieve vraag

Een junction met een negatieve vraag is een externe instroom. Het instromende water heeft de concentratie van de `[SOURCES]`-regel van de junction (`CONCEN` × patroon), net als in EPANET. Een junction zonder bron levert water met concentratie 0 (of de waarde die je met `set_source_quality` instelt). Een `CONCEN`-bron wordt alleen toegepast op stappen waarin de vraag van de junction negatief is. Andere bronsoorten op een junction geven een waarschuwing en worden niet automatisch toegepast.

Andere bronsoorten (`MASS`, `SETPOINT`, `FLOWPACED`) op een actief reservoir geven een `NotImplementedError`; zet dan `auto_reservoir_sources=False` en voed het reservoir met `inject()`.

Als je een reservoir al met `inject()` voedt (bijvoorbeeld via `inject_schedule`), zet dan `auto_reservoir_sources=False`. Anders telt het reservoirwater dubbel; `inject()` geeft een waarschuwing als je een automatisch gevoed reservoir kiest.

`set_mixed_pipes(mask)` behandelt de leidingen in `mask` als volledig gemengde volumes (zoals een tank) in plaats van als Lagrangiaanse segmenten. Dit is **experimenteel**: het werkt niet goed voor leidingen met echte doorstroming, omdat het de volumebalans kan verstoren. Gebruik het alleen voor leidingen met vooral stilstaand water dat heen-en-weer beweegt.

### Stabiliteitsfuncties

```python
from nzingaflow import recommended_dt, check_dt
```

#### `recommended_dt()`

```python
recommended_dt(
    pipe_length:  ndarray,          # (n_pipes,) [m]
    velocity:     ndarray,          # (n_pipes,) [m/s]
    k_bulk:       ndarray,          # (n_species,) [1/s]
    k_wall_vol:   ndarray | None,   # (n_pipes, n_species) [1/s]
    safety:       float = 0.9,
    min_dt:       float = 0.1,
    max_dt:       float = 3600.0,
) -> float
```

Berekent `min(dt_CFL, dt_rxn) × safety`, begrensd tussen `min_dt` en `max_dt` (de ondergrens wordt nooit groter dan de CFL-grens), waarbij:
- **CFL:** `dt_CFL = min(L / v)` over alle leidingen met `L > 0` (elementen met lengte 0, zoals afsluiters met `include_valves=True` en pompen, worden genegeerd; ze geven anders `dt_CFL = 0`)
- **Reactie:** `dt_rxn = 0.1 / k_max` (10× veiligheidsmarge)

#### `check_dt()` — retourneert rapport-dict

```python
report = solver.check_stability(dt=5.0, decay_k=np.array([0.001]))
# {
#   "cfl_ok":      bool,
#   "reaction_ok": bool,
#   "stable":      bool,
#   "dt_rec":      float,
#   "cfl_ratio":   float,   # dt / dt_CFL  (< 1 is veilig)
#   "violations":  list[str],
# }
```

#### `MassBalanceTracker`

Activeren met `track_mass=True`:

```python
solver = NzingaFlowSolver("netwerk.inp", n_species=1, track_mass=True)
# ... simulatie ...
mb = solver.mass_balance()
# {
#   "injected":      ndarray,   # massa ingespoten per stof
#   "in_system":     ndarray,   # massa nog in segmenten
#   "in_tanks":      ndarray,   # massa die nu in tanks zit
#   "bulk_decay":    ndarray,   # gecumuleerd bulkverlies
#   "wall_decay":    ndarray,   # gecumuleerd wandverlies
#   "outflow":       ndarray,   # massa via eindknopen en via verbruik op andere knopen verlaten
#   "leakage":       ndarray,   # massa verloren via lekkage (leakage_fraction)
#   "mixing":        ndarray,   # massaverschil door debietgewogen knoopmenging (telt als invoer)
#   "accounted":     ndarray,   # in_system + in_tanks + verval + outflow + leakage
#   "balance_error": ndarray,   # |injected + mixing − accounted| / injected per stof
#   "ok":            bool,      # True als fout < 1%
# }
```

Wat als *injected* wordt geboekt: `inject()` / `inject_pipe()`, de beginmassa uit `set_initial_quality()`, massawijzigingen doordat `booster_inject()` bestaande segmenten overschrijft (`record_injection_mass()`) en de EPANET-tankvolume-reset bij `update_hydraulics()`. Verval wordt exact gemeten rond de vervalstap en per segment gesplitst in bulk- en wandverlies (`k_bulk / (k_bulk + k_wall)`); tankverval wordt als bulkverval geboekt. Wie `MassBalanceTracker.record_step()` zelf aanroept zonder `decay_loss=` krijgt de oudere schatting op basis van de massa van de vorige stap.

---

### `merge_segments()`

```python
from nzingaflow import merge_segments

n_verwijderd = merge_segments(
    store,               # SegmentStore
    tol=1e-6,            # concentratietolerantie [mg/L]
    min_volume=1e-12,    # segmenten kleiner dan dit worden altijd verwijderd [m³]
    n_pipes=0,           # leidingaantal voor CSR-index (0 = auto-detectie)
)
```

Algoritme: iteratieve parallel-reductie (O(n log n)); Numba JIT-kernels met early-exit kandidaatdetectie. Wordt automatisch uitgevoerd door de solver elke `merge_interval` stappen.

---

## Geavanceerd gebruik

### Numba warmup

```python
solver = NzingaFlowSolver("netwerk.inp", n_species=2)
solver.warmup_numba()   # ~1 s eenmalig; daarna zijn stappen snel

runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)
results = runner.run(decay_k=np.array([0.001, 0.0]))
```

Of gebruik de losse functies:

```python
from nzingaflow import warmup_numba, warmup_numba_merging, USE_NUMBA

print(f"Numba beschikbaar: {USE_NUMBA}")
warmup_numba(n_species=2)
warmup_numba_merging(n_species=2)
```

### Tijdvariabele injectie met callback

```python
def injectie(t: float, solver: NzingaFlowSolver):
    """Injecteer alleen als het debiet bij R1 boven 10 L/s ligt."""
    flow, _ = solver._get_hydraulics()
    out_pipes = solver._node_outpipes[solver.node_index["R1"]]
    q_tot = sum(flow[p] for p in out_pipes)
    if q_tot > 0.01:
        solver.inject("R1", C_vector=[1.0], volume=q_tot * 5.0)

results = runner.run(decay_k=np.array([0.0003]), inject_fn=injectie)
```

### Booster-injectiestations

```python
booster_schedule = {
    "B1": [(6*3600, 18*3600, np.array([0.8]))]  # 0.8 mg/L van uur 6–18
}

results = runner.run(
    decay_k=np.array([0.0003]),
    inject_schedule={"R1": [(0, 86400, np.array([1.0]))]},
    booster_schedule=booster_schedule,
)
```

### Aanbevolen tijdstap bepalen

```python
solver = NzingaFlowSolver("netwerk.inp", n_species=1)
dt_opt = solver.recommended_dt(decay_k=np.array([0.001]))
print(f"Aanbevolen tijdstap: {dt_opt:.1f} s")

runner = EPSRunner(solver, qual_dt=dt_opt, hyd_dt=300.0, duration=86400.0)
```

### Geochemisch rapport

```python
C_monster = np.array([0.5, 7.8, 3.0, 75.0, 0.05, 0.02])
rapport = solver.geochem_report(C_monster)

print(f"pH:  {rapport['pH']:.2f}")
print(f"LSI: {rapport['lsi']:.3f}  (>0 = aankorsting, <0 = corrosief)")
for mineraal, si in rapport['saturation_indices'].items():
    print(f"  {mineraal}: SI = {si:.3f}")
```

### Massabalanscontrole

```python
solver = NzingaFlowSolver("netwerk.inp", n_species=1, track_mass=True)
runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=3600.0)
results = runner.run(
    decay_k=np.array([0.001]),
    inject_schedule={"R1": [(0, 3600, np.array([1.0]))]},
)

mb = solver.mass_balance()
print(f"Ingespoten: {mb['injected'][0]:.4f} kg")
print(f"In systeem: {mb['in_system'][0]:.4f} kg")
print(f"In tanks:   {mb['in_tanks'][0]:.4f} kg")
print(f"Bulkverval: {mb['bulk_decay'][0]:.4f} kg")
print(f"Uitstroom:  {mb['outflow'][0]:.4f} kg")
print(f"Fout:       {mb['balance_error'][0]*100:.3f}%  OK={mb['ok']}")
```

### Directe injectie in een leiding

```python
solver.inject_pipe(
    pipe_uid="P100",
    C_vector=np.array([2.0]),
    volume=0.01,
    x=solver.pipe_length[solver.pipe_index["P100"]] / 2,  # midden van leiding
)
```

### Laag-niveau: gecombineerd verval direct gebruiken

```python
from nzingaflow.lta import build_combined_exp, combined_decay_multi

# Eenmalig bouwen per hydraulica-update (of bij dt-wijziging)
cexp = build_combined_exp(
    k_bulk=np.array([0.001, 0.0]),
    k_wall_vol=solver._k_wall_vol,   # (n_pipes, n_species) [1/s]
    dt=5.0,
    n_pipes=len(solver.pipe_ids),
)

# Elke tijdstap toepassen — één geheugenpass, geen exp()-berekening
combined_decay_multi(solver.segments.C, solver.segments.pipe, cexp,
                     n=solver.segments.n)
```

---

## Wandreacties

NzingaFlow implementeert het twee-film-model van Rossman (1994), uitgebreid in v1.1.0 met een drieregime Sherwood-correlatie, temperatuurafhankelijkheid en stagnatie-correctie.

### Filmtransportmodel

```
Re    = v · D / ν
Sh    = 0.023 · Re^0.83 · Sc^(1/3)                                (turbulent, Re > 4000)
Sh    = (3.66³ + max(1.615·(Re·Sc·D/L)^(1/3) − 0.7, 0)³)^(1/3)  (laminair, Re < 2300)
Sh    = lineaire interpolatie Sh_lam ↔ Sh_turb                    (transitie, 2300 ≤ Re ≤ 4000)
k_f   = Sh · D_mol / D                       [m/s]   (convectief)
k_f   = max(k_f, 4·D_mol/D)  voor Re < 10   [m/s]   (stagnatie-minimum)
k_eff = k_f · k_w / (k_f + k_w)                  (serieschakeling, wall_mode='two_film')
k_vol = k_eff · 4 / D                    [1/s]    (cilinder A/V = 4/D)
```

**Wijzigingen t.o.v. v1.0.0:** de vroegere harde drempel bij Re=4000 gaf bij nachtsituaties in DN100-leidingen een factor 1.5× fout. Het stagnatie-minimum voorkomt onderschatting bij nagenoeg nul-snelheid.

### Temperatuurafhankelijkheid (optioneel, v1.1.0)

Geef `temperature` [°C] mee aan `NzingaFlowSolver` om te activeren:

```
D_mol(T) = D_mol_20 · exp(17000/R · (1/T₀ − 1/T))   [Hayduk & Laudie 1974]
k_wall(T) = k_wall · 1.047^(T−20)                    [Rossman 2000]
```

Effect op k_wall_vol: de factor hangt af van de verhouding tussen film- en wandweerstand. Wanneer de wandreactie de beperkende weerstand is (k_w ≪ k_f), nadert hij θ_w^(T−20), dus 0,50× bij 5 °C en 1,58× bij 30 °C. Voor een uitgewerkt voorbeeld (D = 0,1 m, v = 0,05 m/s, L = 500 m, k_w = 1e-5 m/s) geeft `compute_wall_k()` 0,69× bij 5 °C en 1,25× bij 30 °C.

### k_wall per leiding opgeven

```python
n_pipes = len(solver.pipe_ids)

# Uniform
k_wall = np.full((n_pipes, 1), 5e-6)   # [m/s]

# Per leiding variabel (bijv. op basis van materiaal)
k_wall = np.zeros((n_pipes, 1))
k_wall[0:20] = 1e-5   # gietijzer
k_wall[20:]  = 2e-6   # PVC

solver = NzingaFlowSolver("netwerk.inp", n_species=1, k_wall=k_wall)

# 'direct' modus: k_wall is al de effectieve snelheid (geen filmweerstand)
solver = NzingaFlowSolver("netwerk.inp", n_species=1, k_wall=k_wall, wall_mode='direct')
```

> `k_wall = 0` geeft geen wandreactie, ongeacht de stroomsnelheid.

## Zo krijg je betrouwbare resultaten

NzingaFlow wordt vergeleken met de kwaliteitssolver van EPANET zelf (`tests/test_epanet_referentie.py`; Net1, Net2, Net3 en willekeurige netwerken met tanks, pompen en afsluiters). Met deze instellingen komen de resultaten overeen met EPANET:

1. **Hydraulica:** houd de standaard `hydraulics='eps'`, `include_valves=True`, `include_pumps=True`. Met `'snapshot'` mis je tankstanden, controls en pompschakelingen binnen het uur.
2. **Bronnen:** voed elk reservoir één keer — óf de automatische voeding uit `[SOURCES]`/beginkwaliteit (`auto_reservoir_sources=True`, standaard), óf je eigen `inject()`/`inject_schedule` met `auto_reservoir_sources=False`, niet allebei. Zet de begintoestand met `set_initial_quality()`, of uit de INP.
3. **Kwaliteitstijdstap:** een `qual_dt` van 30–60 s is nauwkeurig voor gangbare distributienetten; 300 s werkt nog (op Net3 loopt het gemiddelde verschil op van 0,1 naar 0,5, bij concentraties van 40–100), maar scherpe fronten vervlakken. Gebruik bij wandreacties `recommended_dt()`.
4. **Deelstappen:** houd `EPSRunner.run(split_at_hydraulic_change=True)` (standaard): een kwaliteitsstap waarin de hydraulica verandert (tank vol/leeg, control) wordt op dat moment gesplitst.
5. **Lange runs op grote netten:** houd `merge_growth=2.0` (standaard). Segmenten worden samengevoegd zodra hun aantal sinds de vorige samenvoeging is verdubbeld; zo blijven geheugen en rekentijd begrensd op dichte rasters.
6. **Controleer de massabalans:** maak de solver met `track_mass=True` en kijk naar `solver.mass_balance()`: `balance_error` hoort op afrondingsniveau te liggen en `|mixing| / injected` klein (tot ongeveer 0,1 % in de geteste netwerken).
7. **Vergelijk waar het ertoe doet:** vergelijk de eerste uren voor een of twee knopen met EPANET (`EN_QUALSTEP` klein, bijv. 10 s). Verschillen komen dan van begintoestand, bronnen of `qual_dt`, niet van het transportschema.

Stilstaande leidingen: onder `stagnant_flow` (standaard EPANET's `Q_STAGNANT` ≈ 3,2e-7 m³/s) telt een leiding als stilstaand; het water blijft staan en reageert alleen.

---

## Veelgestelde vragen

**Q: De simulatie geeft een tijdstapwaarschuwing. Wat moet ik doen?**

Een `qual_dt` groter dan `L/v` van de kortste leiding (CFL) is voor deze solver *geen* instabiliteit: een segment doorloopt korte leidingen binnen één stap (cascade, met de resterende reistijd). De solver waarschuwt daarom alleen voor CFL als er wandreacties zijn, omdat het wandverval van een stap wordt toegerekend aan de leiding waar het segment aan het begin van die stap is. Een stap die te groot is voor de reactiesnelheid geeft altijd een waarschuwing. In beide gevallen geeft `solver.recommended_dt()` een veilige stap. Voor nauwkeurigheid: zie [Zo krijg je betrouwbare resultaten](#zo-krijg-je-betrouwbare-resultaten).

Zie je *"Een segment doorliep in één tijdstap meer dan 256 leidingen"*, dan is `qual_dt` veel te groot voor het netwerk: kies een kleinere stap.

**Q: De massafout is groter dan 1%. Wat zijn mogelijke oorzaken?**

- De tijdstap is te groot voor de reactiesnelheid (zie de tijdstapwaarschuwing)
- Geochemie is actief: niet-lineaire reacties worden niet bijgehouden in de lineaire massabalans
- Je roept `MassBalanceTracker.record_step()` zelf aan zonder `decay_loss=` — verval is dan slechts een schatting op basis van de massa van de vorige stap (de solver zelf meet het exact)
- `balance_error` is relatief ten opzichte van de ingespoten massa, inclusief de beginmassa uit `set_initial_quality()`; een run zonder enige injectie rapporteert 0
- De knoopmenging weegt de instromende leidingen naar debiet (zoals EPANET), niet naar het volume van de segmenten die toevallig in die stap aankomen. Het massaverschil dat dit geeft wordt apart geboekt als `mass_balance()["mixing"]` en telt mee als invoer, zodat `balance_error` sluit tot op afrondingsruis (~1e-14). In de geteste netwerken bleef `|mixing| / injected` over 24–72 uur op of onder ongeveer 0,1 %. Wegen naar het aankomende volume behoudt massa per definitie, maar is getest en wijkt veel meer af van EPANET (Net3: gemiddeld 13 in plaats van 0,1 absoluut verschil), en wordt daarom niet aangeboden

**Q: Hoe haal ik de beste prestaties?**

1. Installeer de extra `numba` (zie Installatie), bijvoorbeeld `pip install -e ".[numba]"` vanuit de broncode
2. Roep `solver.warmup_numba()` eenmalig aan na het aanmaken van de solver, vóór de simulatielus
3. Gebruik `combined_decay_multi` + `build_combined_exp` in plaats van aparte bulk/wand-aanroepen (de solver doet dit automatisch)

**Q: Hoe voeg ik een nieuw PHREEQC-element toe?**

```python
smap = SpeciesMap(
    species_names=["Cl2","pH","Alk","Ca","Fe","Mn","SO4"],
    phreeqc_names=["Cl", None,"Alk","Ca","Fe","Mn","S(6)"],
    units        =["mg/L","","meq/L","mg/L","mg/L","mg/L","mg/L"],
    is_pH        =[False,True,False,False,False,False,False],
)
```

**Q: Wanneer gebruik ik MsxReactionSystem in plaats van GeochemSolver?**

Gebruik `MsxReactionSystem` als uw reacties uit te drukken zijn als gewone differentiaalvergelijkingen (eerste- of hogere-orde kinetiek, biofilmgroei, chloramineverval). Het is sneller dan PhreeqPython en vereist geen extra afhankelijkheden. Gebruik `GeochemSolver` als u volledige thermodynamisch evenwicht, mineraaloplossing/-precipitatie of pH-buffering via PHREEQC nodig heeft.

**Q: Wanneer gebruik ik MsxSimulation (msxlibrary) in plaats van MsxReactionSystem (msx.py)?**

Gebruik `MsxSimulation` als u een bestaand `.msx`-bestand ongewijzigd wilt uitvoeren via de officiële EPANET-MSX C-solver. Dit is handig als de reactievergelijkingen al in een `.msx`-bestand staan, of als u resultaten wilt vergelijken met de referentie-MSX-implementatie. `MsxSimulation` werkt als standalone simulator en koppelt niet met `NzingaFlowSolver`.

Gebruik `MsxReactionSystem` als u reacties in Python wilt definiëren en koppelen aan de NzingaFlow Lagrangian solver via `geochem=rxn`. Dit vereist geen native bibliotheek en is flexibeler voor parameterstudies.

**Q: Hoe modelleer ik leidinglekkage?**

Geef `leakage_fraction` mee aan `NzingaFlowSolver`. Een waarde van `0.12` betekent 12% volumeverlies per leiding. Elk segment verliest per tijdstap proportioneel volume; concentraties blijven ongewijzigd (conservatief mengmodel — geen contaminantinstroom vanuit grondwater). Typische waarden voor Nederlandse distributienetwerken liggen tussen 0.05 en 0.20.

**Q: Worden pompen gesimuleerd?**

Ja, sinds deze versie (`include_pumps=True`, standaard). Een draaiende pomp laat water binnen dezelfde tijdstap door (hij heeft geen lengte); een gesloten pomp blokkeert. Tot en met 1.3.1 vielen pompen buiten de transporttopologie, zodat er geen water langs een pomp kwam: op Net1 en Net3, waar alle aanvoer via pompen loopt, bleef het net op zijn beginkwaliteit.

**Q: Worden afsluiters (kleppen) meegenomen in de transportberekening?**

Ja, standaard sinds deze versie (`include_valves=True`). Alle EPANET-afsluitertypes (PRV, PSV, PBV, FCV, TCV, GPV, PCV) zijn elementen zonder lengte die water binnen dezelfde tijdstap passeert; gesloten afsluiters blokkeren. Tot en met 1.3.1 was `False` de standaard, waarmee al het transport bij een afsluiter stopt; geef `include_valves=False` alleen mee om oude resultaten te reproduceren.

```python
solver = NzingaFlowSolver("netwerk.inp")   # afsluiters en pompen doen mee
```

**Q: Hoe interpreteer ik de Langelier Saturation Index (LSI)?**

| LSI | Betekenis | Risico |
|---|---|---|
| > +0.5 | Sterke CaCO₃-precipitatie | Aankorsting, verstopping |
| 0 tot +0.5 | Lichte verzadiging | Beschermende kalklaag |
| −0.5 tot 0 | Lichte onderverzadiging | Gering corrosierisico |
| < −0.5 | Sterke onderverzadiging | Corrosie van metaalleidingen |

---

## Woordenlijst

| Term | Omschrijving |
|---|---|
| **CFL** | Courant-Friedrichs-Lewy: stabiliteitseis `dt ≤ L/v` voor advectie |
| **CSTR** | Continuously Stirred Tank Reactor: perfect mengingstankmodel |
| **CSR** | Compressed Sparse Row: indexformaat van `SegmentStore.build_csr()` voor gecachede per-leiding sortering |
| **EPS** | Extended Period Simulation: tijdvariabele simulatie met periodiek bijgewerkte hydraulica |
| **LTA** | Lagrangian Transport Approach: transport vanuit het referentiekader van de vloeistof |
| **LSI** | Langelier Saturation Index: maat voor CaCO₃-verzadiging |
| **MSX** | Multi-Species eXtension: EPANET-MSX-compatibele reactielaag voor willekeurige kinetische systemen |
| **MSX native bridge** | Directe ctypes-koppeling met `libepanetmsx`; implementatie in `msxlibrary.py` |
| **PHREEQC** | Geochemisch rekenprogramma van de USGS |
| **SoA** | Structure of Arrays: opslagopzet waarbij elke eigenschap een aparte array is |
| **`k_bulk`** | Bulkvervalconstante [1/s]: eerste-orde verval in de waterkolom |
| **`k_wall`** | Wandreactiesnelheid [m/s]: reactie aan de binnenzijde van de leiding |
| **`combined_exp`** | Gecombineerde vervalfactor-tabel `(n_pipes × n_species)` = `exp(-(k_bulk + k_wall_vol) × dt)`; voorberekend door `build_combined_exp()` |
| **`leakage_fraction`** | Fractie van leidingdebiet dat per tijdstap lekt; segmenten krimpen zonder concentratieverandering |
| **`temperature`** | Watertemperatuur [°C] voor Arrhenius/Hayduk-Laudie correcties op diffusiviteit en k_wall |
| **segment** | Lagrangiaans vloeistofelement met vast volume, positie en concentratieprofiel |

---

## Versiehistorie

### Unreleased

**Verbeteringen na Review 2.** Splitsingen zijn gevectoriseerd en segmenten worden ook samengevoegd als hun aantal verdubbelt (`merge_growth`), wat dichte rasters meer dan tien keer sneller maakt; een kwaliteitsstap wordt gesplitst bij een hydraulische verandering erbinnen; de massabalans boekt de mengcorrectie en sluit exact; de CFL-waarschuwing verschijnt alleen bij wandreacties; `EPSRunner.to_dataframe()`; referentietests tegen EPANET. Zie CHANGELOG_NL.md.

**Review 2 — pompen en afsluiters in het transport, de tijdsimulatie van EPANET, verbruik op knopen.** Pompen laten water door (`include_pumps=True`), afsluiters doen standaard mee (`include_valves=True`), de hydraulica volgt de tijdsimulatie van EPANET (`hydraulics='eps'`), verbruik verlaat het net op elke knoop, segmenten schieten niet meer ongemengd door mengknopen en slaan de menging achter een afsluiter niet meer over, en knopen achter overgeslagen afsluiterketens en reservoirs met een bron rapporteren de juiste concentratie. Zie CHANGELOG_NL.md voor de details en de vergelijking met EPANET.

**Bugfixbatch 2 — overshoot bij leidingovergang, tankinstroom, CFL, massabalans, EPS-stappen**

- `solver._handle_exits()`: de afstand voorbij het leidingeinde gaat nu als *tijd* mee naar de volgende leiding; eerder werd elke leidingpassage naar boven afgerond op hele tijdstappen (gemiddeld ≈ dt/2 te lang per leiding).
- **Tankbron (nieuw).** Tanks nemen aankomende segmenten op en geven water als nieuwe segmenten (`x = 0`, `volume = Q·dt`, `C = C_tank`) af aan hun uitgaande leidingen. De CSTR is massabehoudend met tankmassa als toestand; `set_initial_quality()` initialiseert tanks; `mass_balance()` rapporteert `in_tanks`. `_update_tanks()` verdunt niet meer met C = 0 op stappen zonder aankomend segment.
- `solver._get_tank_volumes()`: tankvolume omgerekend van ft³ naar m³ bij US-debieteenheden (`units.volume_to_m3()`).
- `recommended_dt()` / `check_dt()`: elementen met lengte 0 worden genegeerd (afsluiters met `include_valves=True` gaven `dt_CFL = 0`).
- `MassBalanceTracker`: lekkage wordt geboekt (`leakage`, `record_leakage()`); overschrijvingen door `booster_inject()` worden geboekt (`record_injection_mass()`); verval wordt exact gemeten (`record_step(..., decay_loss=...)`); `set_initial_quality()` boekt de beginmassa.
- `EPSRunner`: floating-point-veilig aantal stappen (`_n_steps()`, ook gebruikt door `time_axis()`).

**Bugfixbatch 1 — vervalcache, leidinglengte (US-eenheden), tank-CSTR, `time_axis`**

- `solver.step()`: de gecombineerde-vervalcache wordt herbouwd bij elke wijziging van `decay_k` (exacte vergelijking i.p.v. `atol=1e-8`, dat wijzigingen onder ≈ 0,001/dag negeerde).
- Leidinglengte omgerekend van ft naar m bij US-debieteenheden in `hydraulics.get_topology()` en `parse_inp()` (`units.length_to_m()`).
- `lta.tank_step_implicit()`: de noemer gebruikt `Q_in` i.p.v. `Q_out`; een lege tank geeft geen `NaN` meer.
- `EPSRunner.time_axis()` begint bij `qual_dt` in plaats van bij 0.

Details: zie [CHANGELOG_NL.md](CHANGELOG_NL.md).

### 1.3.1

- **Bugfix — `PhreeqSolutionMode` zat niet daadwerkelijk in de simulatielus.** `step()` bouwt `node_inflows` nu zelf op, `sol_ids` blijft synchroon bij verwijderen, splitsen en injecteren, en segment-merging wordt in deze modus overgeslagen (bekende beperking). Nieuwe methoden `on_segment_added()`, `mirror_removal()`, `copy_solution()`; gebruiksvoorbeelden gecorrigeerd.

### 1.3.0

- **Hydraulica-refactor + `units.py`.** Interne opbouw van `HydraulicModel` herzien rond `Topology`/`HydraulicState`-dataclasses, met een gecachede topologie/leidinglijst en een read-once hydraulica-snapshot na `solve()`. Publieke API ongewijzigd, op twee toevoegingen na: `close()` en context-manager-ondersteuning (`with HydraulicModel(...) as hm:`) voor expliciete opruiming van de EPANET-sessie (`EN_closeH`).
- De interne hydraulische solver vervangen door een sessie-hergebruikende implementatie (`EN_openH()` blijft open tussen `solve()`-aanroepen; `EN_INITFLOW` voor correct cold-start-gedrag), wat de EPS-performance verbetert.
- Nieuwe module `nzingaflow/units.py`: centraliseert EPANET-eenhedenconversies en -enums (lost AFD/MLD- en diameter/snelheid-US↔SI-conversiebugs op), nu gedeeld door `hydraulics.py` en `parse_inp.py`.
- `parse_inp.py` bijgewerkt om typed node/link-klassen en de gecorrigeerde eenhedenconversies te gebruiken.
- **Bugfix** — `_get_tank_volumes()` gebruikte een niet-bestaand attribuut (`n.volume`); de ingeslikte `AttributeError` zorgde dat elke tank de fallback van 1000 m³ meldde i.p.v. het EPANET-volume.
- Nieuwe tests: `tests/gen_grid_network.py`; `tests/test_epynet_networks.py` uitgebreid met sessie-hergebruik/regressie-, tankvolume- en memoisatiecontroles.

### 1.2.2

- **MSX native library bridge — meegeleverde binaries + kritieke bugfixes.** `msxlibrary.py` (`MsxSimulation`/`MsxNativeLib`) was sinds de introductie in 1.2.0 in de praktijk niet functioneel: er was geen native bibliotheek op het systeem beschikbaar, en zelfs met de bibliotheek aanwezig faalde de brug alsnog door meerdere onderliggende bugs.
- Native binaries worden nu meegeleverd in `nzingaflow/lib/`: `libepanetmsx.so`/`libepanet2_msx.so` (Linux x86-64) en `epanetmsx.dll`/`epanet2_msx.dll` (Windows x86-64), gebouwd vanuit de officiële EPANET-MSX 2.0-broncode (github.com/USEPA/EPANETMSX). macOS nog niet meegebouwd — zie `nzingaflow/lib/README.txt`.
- Fix: `MSXstep` gebruikte `c_long` in plaats van `c_double` voor de tijdsparameters — een ABI-mismatch t.o.v. de MSX 2.0 C-API (mogelijk geheugencorruptie op Windows, stilzwijgend foutieve tijdswaarden elders).
- Fix: `_epanet_open()` was een no-op; `ENopen()` werd nooit aangeroepen vóór `MSXopen()`, terwijl MSX daarvan afhankelijk is voor de gedeelde netwerk-state. Nu daadwerkelijk geopend via een nieuwe `en_open()`/`en_close()`-binding.
- Fix: node-/link-tellingen en -namen liepen via `MSXgetcount`/`MSXgetID`, die dat objecttype niet ondersteunen (alleen SPECIES/CONSTANT/PARAMETER/PATTERN) — gaf overal `MSX fout 515`. Omgezet naar de juiste EPANET-laag (`ENgetcount`, `ENgetnodeid`, `ENgetlinkid`, `ENgetnodeindex`, `ENgetlinkindex`), met een eigen foutvertaler (`ENgeterror`) omdat EN- en MSX-foutcodes verschillend genummerd zijn.
- Fix — **naamconflict met epynet**: de epanet2-bibliotheek waartegen `libepanetmsx` linkt, deelde haar naam (en op Linux: haar SONAME) met epynet's eigen bundled epanet2-bibliotheek. Beide tegelijk in hetzelfde proces (zoals bij NzingaFlow, dat van epynet afhankelijk is) liet de dynamic linker/Windows-loader stilzwijgend naar het verkeerde, al-geladen exemplaar resolveren. Opgelost met een unieke naam (`libepanet2_msx.so` / `epanet2_msx.dll`) voor de companion-bibliotheek.
- Documentatie: de eerdere verwijzing naar EPANET-MSX **1.1** (de bron van de `MSXstep`-bug) is overal gecorrigeerd naar **2.0**.
- Nieuwe `tests/test_msxlibrary.py`, tegen het officiële arseenoxidatie-voorbeeldnetwerk (USEPA EPANETMSX Examples/), inclusief regressietests voor bovenstaande bugs.
- Achterwaarts compatibel: de publieke API van `MsxSimulation`/`MsxNativeLib` is ongewijzigd; dit is uitsluitend een bugfix- en bundelingsrelease.

### 1.2.1

- **Afsluiters in transporttopologie** (`include_valves`-parameter): alle EPANET-afsluitertypes (PRV, PSV, PBV, FCV, TCV, GPV, PCV) kunnen nu samen met leidingen worden opgenomen in de Lagrangian transporttopologie via `include_valves=True` op `HydraulicModel` en `NzingaFlowSolver`. Voorheen sloot NzingaFlow afsluiters altijd uit, wat geen verblijftijd/verval over afsluiterelementen berekende en topologische ontkoppeling kon veroorzaken wanneer een afsluiter de enige verbinding tussen twee netwerksegmenten was. Standaard `False`; achterwaarts compatibel.
- **Bugfix — `include_pumps=True` crashte op `diameter`**: `HydraulicModel.get_topology()` gebruikte `lnk.diameter` zonder fallback, terwijl epynet `Pump`-objecten geen `diameter` static property hebben. Elk netwerk met een echte pomp gaf hierdoor een `AttributeError` zodra `include_pumps=True` werd gebruikt. Opgelost met dezelfde `getattr(..., 0.0)`-fallback die al voor de lengte van afsluiters werd gebruikt; pompen worden nu behandeld als oppervlakteloze elementen.
- Regressietests voor beide punten toegevoegd in `tests/test_epynet_networks.py` (echte EPANET `.inp`-netwerken via epynet, gemarkeerd `requires_epynet`).

### 1.2.0

- **Nieuwe module `msxlibrary.py`** — directe ctypes-brug naar de officiële EPANET-MSX C-bibliotheek (`libepanetmsx.so` / `epanetmsx.dll`).
- **`MsxNativeLib`** — dunne wrapper rond alle `MSX_*` C-functies; automatische signatuurbinding en foutvertaling naar `MsxError`.
- **`MsxSimulation`** — hoog-niveau orchestrator met `load()`, `run()`, context-manager en schrijfhulpers (`update_initial_quality`, `configure_source`, `update_constant`, `add_time_pattern`).
- **`MsxSimulationResult`** — tijdreeksen `(T × N × S)` en `(T × L × S)` met `node_concentrations()`, `link_concentrations()`, `to_dataframe()`.
- **`MsxNetworkState`**, **`MsxSpecies`**, **`MsxSourceRecord`** — gestructureerde dataklassen voor netwerk-snapshots na `load()`.
- **`run_msx(inp, msx)`** — volledige simulatie in één aanroep.
- Automatische bibliotheekdetectie voor Windows, Linux en macOS.
- Alle nieuwe klassen geëxporteerd vanuit `nzingaflow.__init__`.
- Achterwaarts compatibel: bestaande `MsxReactionSystem`-code werkt ongewijzigd.

### 1.1.0

- **Drieregime Sherwood-correlatie** in `compute_wall_k()`: laminair (Graetz + entry-length), transitie (lineaire interpolatie), turbulent (Dittus-Boelter). Elimineert factor 1.5× fout bij nachtsituaties in DN100-leidingen.
- **Temperatuurcorrectie** (`temperature=`-parameter): Arrhenius-correctie op D_mol (Hayduk & Laudie 1974) en θ=1.047-correctie op k_wall (Rossman 2000). Effect: afhankelijk van de condities; zie de sectie Wandreacties.
- **Stagnatie-minimum** in `compute_wall_k()`: minimaal filmtransport `k_f_min = 4·D_mol/D` voor Re < 10.
- **Lekkagemodellering** (`leakage_fraction=`-parameter): proportioneel volumeverlies per segment per tijdstap zonder contaminantinstroom.
- **`wall_mode`-parameter**: `'two_film'` (standaard, EPANET-compatibel) of `'direct'` (k_wall is al k_eff).
- **`MsxReactionSystem`** (`nzingaflow.msx`): EPANET-MSX 2.0-compatibele reactielaag met `RATE`, `EQUIL`, `FORMULA` en wandsoorten. Vijf numerieke solvers: `euler`, `rk4`, `ros2` (stijf, geen scipy), `rk45`, `radau`.
- **Ingebouwde expressie-parser** (gebaseerd op EPANET-MSX `mathexpr.c`): geen sympy of eval() nodig; compile-time validatie.
- **ROS2-solver** (gebaseerd op EPANET-MSX `ros2.c`, Verwer et al. 1999): adaptief Rosenbrock 2(1) zonder scipy-afhankelijkheid.
- **Kant-en-klare MSX-modellen**: `chloramine_decay_msx`, `chlorine_nom_msx`, `arsenic_oxidation_msx`.
- Alle nieuwe parameters zijn achterwaarts compatibel; defaults reproduceren v1.0.0-gedrag.

### 1.0.0

- Eerste release
- Vectorized LTA, multi-species, wandreacties, tanks, EPS
- GeochemSolver met PhreeqPython-integratie
- MassBalanceTracker, CFL-controle
- Parallel-reductie segmentmerging (O(n log n))
- Flow reversal detectie en segmentspiegeling
- Numba JIT-kernels voor de hot-path kernels (ongeveer 4–9× per kernel; 1,4–1,9× voor `merge_segments()` en een volledige tijdstap)
- Gecombineerd bulk + wandverval in één geheugenpass (`combined_decay_multi` / `build_combined_exp`)
- Vectorized junction-routing via `_node_type` / `_node_out0`-cache (~734× t.o.v. Python-lus)
- CSR pipe-index in `SegmentStore` (gecachede lexsort voor `merge_segments`)
- Pre-allocated solver-buffers; geen heap-allocaties in hot-path
- `exit_detect()` als expliciete pre-allocated functie
- `warmup_numba()` / `warmup_numba_merging()` voor voorspelbare opstarttijd
- `on_resize`-callback op `SegmentStore` voor synchronisatie van externe buffers
