"""Fixed elapsed-time clock for the EN26 robot host. Session layer only."""
from math import cos, sin, radians, pi
from operator import index

from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdShade as S, Vt

ROOT = "/World/KitchenClock"
def surface_K(room):
    """Kelvin at the passive fixture, keyed by ROOT for Sensors."""
    return room.station["clock"]["ambient_C"] + 273.15


_GLYPH = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg",
          "abc", "abcdefg", "abcdfg")
_ON = Gf.Vec3f(1.40, .92, .35)
_OFF = Gf.Vec3f(.009, .008, .006)
_TYPE = Sdf.ValueTypeNames


class Clock:
    def __init__(self, stage, light):
        self._stage = stage
        self._light = light
        self._second = None

    def publish(self, tick: int):
        """Write once per new observed simulation second, including reset."""
        if isinstance(tick, bool) or index(tick) < 0:
            raise ValueError("Expected a non-negative integer 20 Hz tick")
        second = index(tick) // 20
        if self._second == second:
            return
        minutes, ss = divmod(second, 60)
        hh, mm = divmod(minutes, 60)
        if hh > 99:
            raise ValueError("Elapsed time exceeds the two-digit hour display")
        colours = []
        for digit in f"{hh:02d}{mm:02d}{ss:02d}":
            for bar in "abcdefg":
                colours.extend([_ON if bar in _GLYPH[int(digit)] else _OFF] * 4)
        colours.extend([_ON] * (4 * 10))  # four steady twelve-sided dots
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            if not self._light.Set(Vt.Vec3fArray(colours)):
                raise RuntimeError("Clock lens primvar did not publish")
        self._second = second


def _finish(stage, name, colour, roughness, metal=0., led=False):
    path = ROOT + "/Finishes/" + name
    mat = S.Material.Define(stage, path)
    sh = S.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", _TYPE.Color3f).Set(colour)
    sh.CreateInput("roughness", _TYPE.Float).Set(roughness)
    sh.CreateInput("metallic", _TYPE.Float).Set(metal)
    if led:
        reader = S.Shader.Define(stage, path + "/Radiance")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", _TYPE.Token).Set("clockRadiance")
        reader.CreateOutput("result", _TYPE.Float3)
        sh.CreateInput("emissiveColor", _TYPE.Color3f).ConnectToSource(
            reader.ConnectableAPI(), "result")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _mesh(stage, path, points, faces, mat):
    m = G.Mesh.Define(stage, ROOT + "/" + path)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr(points)
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    m.CreateExtentAttr(G.PointBased.ComputeExtent(points))
    S.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def _shell(stage, path, mat, width, height, radius, rear, front, bevel,
           *, foot=False):
    # Rounded x-z outline. Counter plinth uses the same profile rotated flat.
    points, faces = [], []
    for depth, inset in ((rear, bevel), (rear-bevel, 0),
                         (front+bevel, 0), (front, bevel)):
        for corner, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for step in range(6):
                a = (corner + step / 5) * pi / 2
                x = sx*(width/2-radius) + (radius-inset)*cos(a)
                z = sz*(height/2-radius) + (radius-inset)*sin(a)
                points.append((x, z, -depth) if foot else (x, depth, z))
    n = len(points)//4
    faces.append(tuple(reversed(range(n))))
    for j in range(3):
        for i in range(n):
            p, q = j*n+i, j*n+(i+1)%n
            faces.append((p, q, q+n, p+n))
    faces.append(tuple(range(3*n, 4*n)))
    return _mesh(stage, path, points, faces, mat)


def _lenses(stage, mat):
    points, faces = [], []

    def lens(outline):
        first = len(points)
        points.extend((x, -.0164, z) for x, z in outline)
        faces.extend((first, first+i, first+i+1) for i in range(1, len(outline)-1))

    for centre in (-.120, -.076, -.022, .022, .076, .120):
        for dx, dz, vertical in ((0,1,0), (.5,.5,1), (.5,-.5,1), (0,-1,0),
                                 (-.5,-.5,1), (-.5,.5,1), (0,0,0)):
            bar = [(-.47,0), (-.355,-.115), (.355,-.115), (.47,0),
                   (.355,.115), (-.355,.115)]
            if vertical:
                bar = [(-z, x) for x, z in bar]
            lens([(centre + .029*(dx+x), .029*(dz+z)) for x, z in bar])
    for x in (-.049, .049):
        for z in (-.0125, .0125):
            lens([(x + .004*cos(i*pi/6), z + .004*sin(i*pi/6)) for i in range(12)])
    mesh = _mesh(stage, "Case/Lenses", points, faces, mat)
    return G.PrimvarsAPI(mesh).CreatePrimvar("clockRadiance", _TYPE.Color3fArray,
                                              G.Tokens.uniform)


def install(room):
    """Call after adapter.install() on the host thread, before initial render."""
    stage = room.stage
    mount = room.station["clock"]
    position = tuple(mount["position_m"])
    yaw, scale, support = mount["yaw_degrees"], mount["scale"], mount["support"]
    if G.GetStageUpAxis(stage) != G.Tokens.z or G.GetStageMetersPerUnit(stage) != 1.:
        raise ValueError("Kitchen clock expects a Z-up stage in metres")
    if stage.GetPrimAtPath(ROOT):
        raise ValueError("A kitchen clock already exists in this room")
    if not stage.GetPrimAtPath(support):
        raise ValueError("Missing clock support " + support)

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        frame = G.Xform.Define(stage, ROOT)
        frame.AddTranslateOp().Set(position)
        frame.AddRotateZOp().Set(yaw)
        frame.AddScaleOp().Set((scale, scale, scale))
        case = G.Xform.Define(stage, ROOT + "/Case")
        wall = mount["wall"]
        case.AddTranslateOp().Set((0, -.035, 0) if wall else (0, 0, .054))
        case.AddRotateXOp().Set(-12. if wall else -26.)
        G.Scope.Define(stage, ROOT + "/Finishes")
        base = _finish(stage, "Rubber", (.027, .030, .032), .72)
        body = _finish(stage, "Enamel", (.13, .16, .16), .32, .22)
        rim = _finish(stage, "Rim", (.51, .39, .25), .28, .76)
        face = _finish(stage, "Screen", (.006, .008, .010), .54)
        led = _finish(stage, "Light", (.005, .004, .003), .53, led=True)
        if wall:
            _shell(stage, "Bracket", base, .202, .048, .009, .0007, -.031, .002)
        else:
            _shell(stage, "Plinth", base, .294, .079, .013, 0, -.014, .002, foot=True)
        _shell(stage, "Case/Enamel", body, .318, .091, .014, .014, -.013, .003)
        _shell(stage, "Case/Trim", rim, .307, .081, .011, -.012, -.015, .001)
        _shell(stage, "Case/Screen", face, .301, .076, .009, -.014, -.016, .0007)
        clock = Clock(stage, _lenses(stage, led))
        clock.publish(room.tick)
    return clock
