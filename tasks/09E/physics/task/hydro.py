"""Single-thread volume quadrature of the native cup, rigid cuts and upright vessels."""
import ctypes as C
import numpy as np

_fields=('pose','rotation','samples_xyz','cut_volume','crest','liquid','floor','rim','steel_xyz','steel_ml',
         'bowl_height','bowl_volume','zone','wet','levels','food_ml','centre','tool')
class State(C.Structure):
    _fields_=([(k,C.c_int) for k in ('cuts','samples','columns','steel','bowl_bins')]
              +[(k,C.c_double) for k in ('column_area','column_height','steel_width','pot_area','cosine','lip_z')]
              +[(k,C.c_void_p) for k in _fields])

_solve=None
def bind(lib):
    global _solve
    _solve=lib.horizontal_hydro;_solve.argtypes=[C.POINTER(State)];_solve.restype=None

def horizontal(L,crest,column_area,column_height,pot_area,bowl_height,bowl_volume):
    if _solve is None:return False
    if not hasattr(L,'hydro_result'):
        L.hydro_result=np.empty(5);L.load_vol=np.empty(5)
        L.buoyancy_centre=np.empty((len(L.vol),3))
    arrays=(L.pose,L.rot,L.quadrature,L.vol,crest,L.ml,L.floor,L.rim,L.tool_cells,L.tool_cell_ml,
            bowl_height,bowl_volume,L.zone,L.immersed,L.levels,L.load_vol,L.buoyancy_centre,L.hydro_result)
    # Only contiguous arrays leave the Python binding. The two axis-permuted
    # vector products used by general USD consumers are copied when needed.
    inputs=[np.ascontiguousarray(a) for a in arrays[:13]]
    state=State(len(L.vol),L.quadrature.shape[1],len(L.floor),len(L.tool_cells),len(bowl_volume),
                column_area,column_height,L.tool_cell_width,pot_area,L.cos,L.lip[2],
                *[a.ctypes.data for a in (*inputs,*arrays[13:])])
    _solve(C.byref(state))
    L.cup_displaced_ml,L.cup_wet_fraction=L.hydro_result[:2]
    L.cup_buoyancy_point=L.hydro_result[2:]
    return True
