# Authoring Kitchen 01

The published scene already includes the live layer. The builder is for working on a separate local **copy** of this dataset. It replaces that copy's furnished layer, package artwork, scene entry and manifest. Keep the versioned download intact. Use the source checkout, USD, SciPy, NumPy, Pillow and the DejaVu font family on Linux. Supply the RoboWorld library root containing `objects/misc/five_stage_steak_cooking/model.usda`.

```sh
mkdir -p runs
cp -a "$ROBOKITCHEN_ASSETS" ./runs/experiment
python tools/kitchen/build.py ./runs/experiment "$ROBOWORLD_ASSETS"
ROBOKITCHEN_ASSETS="$PWD/runs/experiment" python -c 'from robokitchen.data import check_stages; print(check_stages())'
robokitchen-geometry --scene runs/experiment/scenes/kitchen_01/scene.usda --out runs/geometry --mode both --times 0 --tol-mm 1
```

The release launcher checks a pinned digest. A local edit produces a new manifest that must be reviewed and pinned separately before release. USD layer serialization and font versions can change file hashes.

* `cold.py` moves ranges of visual and collision prims from this specific clearance layer to new rigid bodies. Preserve those source indices when editing the room or update the ranges and verify every group. Door shelves, rails and mounting hardware stay attached. The movable cuts of beef use the local RoboWorld raw steak inside one rigid retail tray per pack. Packaging does not simulate unwrapping.
* `counter.py` builds the sink hardware, counter props and appliance details. `terrace.py` closes the dining end of the room with a fixed light and a sliding leaf. `printshop.py` draws fictional labels. The authoring helpers take millimetres and write SI units to USD.
* The room and camera tracks under `pi1/` reference their archived layers independently of the live entry. Never bake a physical rollout back into those layers.

## Shape references

The gooseneck and knob draw on the [Fellow Stagg EKG](https://fellowproducts.com/collections/ekg-family-kettles/products/stagg-ekg-electric-pour-over-kettle?variant=47639990075492). The chef's knife takes its handle and bolster cues from the [WÜSTHOF Classic](https://wusthof.com/products/wusthof-classic-8-cooks-knife-1040100120?variant=43026828755095). The blade slots follow the general form of a [Lamson turner](https://lamsonproducts.com/product/2-x-4-or-3-x-5-slotted-turner-pom-handle/?attribute_pa_handle-material=walnut). The wall plate is based on a [Leviton duplex receptacle](https://leviton.com/products/5320-sw). The lidded bin uses the proportions and mounting idea of the [Joseph Joseph Compo](https://us.josephjoseph.com/products/compo-food-waste-caddy-gray). These are visual design references. Dimensions, masses and contact envelopes are simulation estimates. Product photos are not distributed.
