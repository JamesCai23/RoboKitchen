"""Enthalpies use liquid water at 22 °C as reference."""

from robokitchen.materials.fluid import WATER

SIGMA = 5.670374419e-8
LV = 2450000.0
CP = WATER.cp
REF = 22.0


def radiation(T, room):
    return SIGMA * ((T + 273.15) ** 4 - (room + 273.15) ** 4)
