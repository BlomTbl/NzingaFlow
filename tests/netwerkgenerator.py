"""Generator van kleine, willekeurige EPANET-netwerken (tank, pomp met controls, TCV)
voor de referentietest tegen EPANET. Deterministisch per seed."""

import random


def maak(seed, n=25, tank=True, pomp=True, klep=True):
    rng = random.Random(seed)
    xy = {f"J{k}": (rng.uniform(0, 2000), rng.uniform(0, 2000)) for k in range(n)}
    junc = list(xy)
    pipes = []
    # boom + extra lussen
    for k in range(1, n):
        a = junc[k]
        b = junc[rng.randrange(0, k)]
        pipes.append((a, b) if rng.random() < 0.5 else (b, a))
    for _ in range(n // 3):
        a, b = rng.sample(junc, 2)
        if (a, b) not in pipes and (b, a) not in pipes:
            pipes.append((a, b))
    L = []
    L.append(f"[TITLE]\nfuzz {seed}")
    L.append("[JUNCTIONS]")
    for j in junc:
        L.append(f" {j} {rng.uniform(0, 10):.1f} {rng.uniform(0.5, 8):.2f} D{rng.randrange(3)}")
    if klep:
        L.append(f" VX1 {rng.uniform(0, 10):.1f} 0.5")
    L.append("[RESERVOIRS]\n R1 60 RH\n R2 55")
    if tank:
        L.append("[TANKS]\n T1 30 4 1 8 15 0")
    L.append("[PIPES]")
    i = 0
    for a, b in pipes:
        i += 1
        L.append(
            f" P{i} {a} {b} {rng.uniform(20, 600):.1f} {rng.choice([100, 150, 200, 250])} 100 0 Open"
        )
    i += 1
    L.append(f" P{i} R1 J0 50 300 120 0 Open")
    r2 = rng.choice(junc[n // 2 :])
    if pomp:
        pomp_regel = f"[PUMPS]\n PU1 R2 {r2} HEAD C1"
    else:
        i += 1
        L.append(f" P{i} R2 {r2} 80 250 120 0 Open")
    if tank:
        tj = rng.choice(junc[1:])
        i += 1
        L.append(f" P{i} {tj} T1 100 200 120 0 Open")
    if klep:
        a, b = pipes[rng.randrange(len(pipes))]
        i += 1
        L.append(f" P{i} VX1 {b} 30 150 100 0 Open")
        L.append(f"[VALVES]\n V1 {a} VX1 150 TCV 2 0")
    if pomp:
        L.append(pomp_regel)
    L.append("[CURVES]\n C1 50 40")
    L.append("[PATTERNS]")
    for d in range(3):
        L.append(f" D{d} " + " ".join(f"{rng.uniform(0.2, 2.5):.2f}" for _ in range(24)))
    L.append(" RH " + " ".join(f"{rng.uniform(0.9, 1.1):.3f}" for _ in range(24)))
    L.append(" Q1 " + " ".join(f"{rng.choice([0.2, 1.0, 1.5]):.2f}" for _ in range(24)))
    if pomp and tank:
        L.append(
            "[CONTROLS]\n LINK PU1 OPEN IF NODE T1 BELOW 2\n LINK PU1 CLOSED IF NODE T1 ABOVE 6"
        )
    L.append("[QUALITY]\n R1 0\n R2 50")
    L.append("[SOURCES]\n R1 CONCEN 100 Q1")
    L.append(
        "[TIMES]\n Duration 24:00\n Hydraulic Timestep 1:00\n Quality Timestep 0:05\n Pattern Timestep 1:00"
    )
    L.append("[OPTIONS]\n Units CMH\n Headloss H-W\n Quality Chemical mg/L")
    L.append("[COORDINATES]")
    for j, (x, y) in xy.items():
        L.append(f" {j} {x:.0f} {y:.0f}")
    if klep:
        L.append(" VX1 0 0")
    L.append("[END]")
    return "\n".join(L) + "\n"
