# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
"""Optional native marshal layer, with no game decisions."""
from libc.stdint cimport int64_t

cdef enum Unit:
    X, Y, TEAM, WORKER, SPEED, ANGLE, RX, RY, CARGO, CELL, SCENT, CAMP, READY, HERO

def pack(list ants, double[:, ::1] units, int width):
    cdef int i
    cdef object a, cell, camp
    cdef bint worker
    if units.shape[0] < len(ants) or units.shape[1] != 14 or width <= 0:
        raise ValueError("Unexpected Ore Siege unit buffer")
    for i in range(len(ants)):
        a = ants[i]
        worker = a.worker
        cell = a.scent_cell if worker else None
        camp = a.camp_target
        units[i,<int>X], units[i,<int>Y] = a.x, a.y
        units[i,<int>TEAM] = a.colony["id"]
        units[i,<int>WORKER] = worker
        units[i,<int>SPEED], units[i,<int>ANGLE] = a.speed, a.angle
        units[i,<int>RX], units[i,<int>RY] = a.recoil_x, a.recoil_y
        units[i,<int>CARGO] = a.cargo if worker else 0
        units[i,<int>CELL] = -1 if cell is None else <int>cell[1]*width + <int>cell[0]
        units[i,<int>SCENT] = a.scent_steps if worker else 0
        units[i,<int>CAMP] = -1 if camp is None else camp
        units[i,<int>READY], units[i,<int>HERO] = a.ready, a.hero_until

def draw_randoms(list ants, int64_t[::1] scouts, double[:, ::1] draws, object random):
    cdef int i
    cdef object a
    if scouts.shape[0] < len(ants) or draws.shape[0] < len(ants) or draws.shape[1] != 2:
        raise ValueError("Unexpected Ore Siege random draw buffer")
    for i in range(len(ants)):
        if scouts[i] < 0:
            a = ants[i]
            if a.worker and not a.cargo:
                draws[i,0] = <double>random() < .84
                draws[i,1] = -.23 + .46*<double>random()

def apply(list ants, double[:, ::1] units, double[:, ::1] result, int width):
    cdef int i, index
    cdef object a, site
    if (units.shape[0] < len(ants) or units.shape[1] != 14
            or result.shape[0] < len(ants) or result.shape[1] != 6 or width <= 0):
        raise ValueError("Unexpected Ore Siege result buffer")
    for i in range(len(ants)):
        a = ants[i]
        a.x, a.y = result[i,0], result[i,1]
        a.recoil_x, a.recoil_y = units[i,<int>RX]*.42, units[i,<int>RY]*.42
        if units[i,<int>WORKER]:
            a.angle = result[i,2]
            if units[i,<int>CARGO]:
                if result[i,4] != units[i,<int>CELL]:
                    index = <int>result[i,4]
                    a.scent_cell = (index % width, index // width)
                    a.scent_steps = <int>result[i,5]
            else:
                index = <int>result[i,3]
                site = None if index < 0 else index
                if site != a.site:
                    a.site, a.dig_ticks = site, 0
