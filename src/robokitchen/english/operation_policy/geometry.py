"""Read the matching USD shape export, never the worker's pass/fail decisions.

At 20 Hz an interval contact can predate the sampled pose. Test its projections
against the swept body envelope between adjacent samples. This broad-phase test
can rule out a grossly misplaced contact, not certify a mesh or material.
"""
from hashlib import sha256
from itertools import product
import json
from .__main__ import unique, nonfinite
from .observers import test, absent, xyz
from .scoring import require, vector, number
from .contact_witness import verify_peaks


def body_bounds(actor):
    points=[]
    for shape in actor["colliders"]:
        m=shape["to_body_row_matrix"]
        require(len(m)==4 and all(len(line)==4 and all(number(x) for x in line) for line in m)
                and all(abs(m[i][3]-int(i==3))<1.e-6 for i in range(4)), "geometry:transform")
        lo,hi=shape["min_m"],shape["max_m"]
        require(vector(lo) and vector(hi) and all(a<=b for a,b in zip(lo,hi)), "geometry:bounds")
        for corner in product(*zip(lo,hi)):
            points.append([m[3][i]+sum(q*axis[i] for q,axis in zip(corner,m)) for i in range(3)])
    require(points,"geometry:no_shapes")
    return [(min(v),max(v)) for v in zip(*points)]


def project(p,r,n):
    x,y,z=xyz(r,n)
    dx,dy,dz=p[0]-x,p[1]-y,p[2]-z
    (a,b,c),(d,e,f),(g,h,i)=r["rot"][n]
    return (a*dx+d*dy+g*dz,b*dx+e*dy+h*dz,c*dx+f*dy+i*dz)


def outside(p,prev,r,n,bounds):
    a,b=project(p,prev,n),project(p,r,n)
    return max(max(lo-max(x,y),min(x,y)-hi,0.) for x,y,(lo,hi) in zip(a,b,bounds))


# Authored equipment and debris weights that are absent from item registries.
# Weighing and fluid ledgers are checked separately by the task observers.
EQUIPMENT={
  "01M":{"BasketStrainer":90.,"Colander":277.,**{"Pulp"+str(i):.85 for i in range(3)}},
  "02M":{"RinseJug":128.,"Funnel":144.,"RackResident":153.,"BristleBrush":98.,"FilterDisk":37.},
  "02P":{"GlassJug":235.,"SteamInsert0":117.,"SteamInsert1":117.,"Steamer0":910.,
         "Steamer1":1130.,"Lid0":210.,"Lid1":230.},
  "03P":{"basket":256.,"spinner_lid":164.,"outer_bowl":438.,"PreBasket":361.},
  "04M":{"SoupKettle":684.,"PlateScraper":212.},
  "06E":{"SlottedBlade":160.,"LinenPad":190.},
  "06P":{"CarryTray":468.,"ExistingLoad":105.},
  "07E":{"HalfShelf":621.,"Towel":119.},
  "08E":{"HerbBoard":363.,"MeatBoard":363.,"AmberBrush":121.,"TealBrush":121.,"Tableware":232.},
  "08M":{"GlassJug":117.,"Graduate":94.,"DryPad":138.},
  "09E":{"SoupLadle":255.,"CounterCloth":140.},
  "09M":{"LowBakeMitts":374.,"HighBakeMitts":374.},
  "10M":{"HotSupperMitts":374.,"ColdDishMitts":374.},
}


def masses(row,key=None):
    stock=row["pieces"]
    if isinstance(stock,list):
        mass={v["id"]:v["mass_g"] for v in stock}
        require(len(stock)==len(mass),"geometry:duplicate_piece")
    else:
        aliases={v:k for k,v in row.get("aliases",{}).items()}
        mass={(n if n in row["rot"] else aliases.get(n,n)):v["mass_g"] for n,v in stock.items()}
        require(len(mass)==len(stock),"geometry:duplicate_mass_actor")
    # Some recordings preserve spare, waste and equipment masses separately.
    for name,scale in (("mass_g",1.),("fresh_kg",1000.)):
        for n,x in row.get(name,{}).items():
            require(n not in mass or abs(mass[n]-scale*x)<=.01,"geometry:trace_mass/"+n)
            mass[n]=scale*x
    for n,x in row.get("crumbs",{}).get("mass_g",{}).items():
        mass[n]=x
    for n,g in EQUIPMENT.get(key,{}).items():
        require(n not in mass or abs(mass[n]-g)<=.01,"geometry:equipment/"+n)
        mass[n]=g
    return mass


def inspect_geometry(path,key,rows,digest):
    source=path.with_name("geometry.json")
    binding=path.with_name("evidence.json")
    if not source.is_file() or not binding.is_file():
        return absent("Geometry or evidence sidecar missing for this run.")
    raw=source.read_bytes()
    geom=json.loads(raw,object_pairs_hook=unique,parse_constant=nonfinite)
    ref=json.loads(binding.read_bytes(),object_pairs_hook=unique,parse_constant=nonfinite)
    dg=sha256(raw).hexdigest()
    require(ref["key"]==key and ref["trace_sha256"]==digest and ref["geometry_sha256"]==dg,
            "geometry:binding_mismatch")
    require(geom["schema"]=="ops.asset_geometry.1","geometry:version")
    bodies=geom["actors"]
    names=set(rows[0]["rot"])
    require(names<=set(bodies),"geometry:missing_actor")
    bounds={n:body_bounds(bodies[n]) for n in names}
    errors={}
    inventory=masses(rows[0],key)
    for n,g in inventory.items():
        parts=[n]+[leaf for leaf in rows[0].get("flexures",{})
                  if rows[0]["aliases"].get(leaf)==n]
        require(number(g) and g>0 and all(a in names for a in parts),"geometry:actor/"+n)
        observed=[bodies[a]["usd_mass_g"] for a in parts]
        if not all(number(x) and x>0 for x in observed) or abs(sum(observed)-g)>.01:
            errors[n]={"trace_g":g,"usd_g":observed}
    # The 1.5 mm boundary matches the pickup/receiver containment tolerance.
    # The exact maximum is retained even for rejected contact envelopes.
    miss=0.
    worst=None
    count=0
    prev=rows[0]
    for r in rows:
        for pair,v in r["contacts_Ns"].items():
            if v<1.e-6:continue
            p=r["contact_m"][pair]
            require(vector(p),"geometry:invalid_point")
            for n in pair.split("/"):
                if n not in bounds:continue
                count+=1
                gap=outside(p,prev,r,n,bounds[n])
                if gap>miss:
                    miss=gap
                    worst=dict(time_s=r["time_s"],pair=pair,body=n)
        prev=r
    seams=None
    if key=="06E" and rows[0].get("griddle_revision")=="pierced-steel-v1":
        from .native_material import check_seams
        seams=check_seams(rows,bounds)
    peaks=verify_peaks(rows,ref,bodies)
    # Representative contact_m can be an earlier sample in the tick. When
    # available the bracketed peak is a stronger measurement of that contact.
    valid=peaks["status"]=="pass" if peaks is not None else miss<=.0015
    return test(not errors and count>0 and valid and (seams is None or seams["status"]=="pass"),
        peaks=peaks,seams=seams,
        protocol=peaks["protocol"] if peaks else "coarse_sweep",
        geometry_sha256=dg,body_count=len(bounds),masses_checked=len(inventory),
        mass_differences=errors,actor_contacts=count,max_envelope_excess_mm=1000.*miss,
        largest_excess=worst,scope="USD mass and swept broad-phase bounds only")
