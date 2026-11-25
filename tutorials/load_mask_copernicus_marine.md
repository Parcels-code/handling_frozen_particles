# Load the wet-mask field from Copernicus Marine Service

The freeze detector needs a **static mask at the velocity-grid nodes**, with `1` for wet nodes and `0` for non-wet nodes. It uses the eight corner values to classify each interpolation cell.

The mask must enter the `FieldSet` as a scalar `parcels.Field` named `mask`. Load, align and validate its source `xarray.DataArray` before constructing the `FieldSet`; do not attach it afterwards with `fieldset.add_context()`.

## Load and validate the mask

This example is for the regular-grid currents of [Global Ocean Physics Analysis and Forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/services). Its static dataset, `cmems_mod_glo_phy_anfc_0.083deg_static`, provides the mask in the `bathy` part. Other products may require a different dataset and mask.

Use the same Python environment as your simulation, with `copernicusmarine` installed. If you have not configured your Copernicus Marine credentials, run this once interactively:

```python
import copernicusmarine

copernicusmarine.login()
```

Assume that `uo`, `vo` and `wo` are the velocity DataArrays already selected for your simulation. Load the mask on exactly the same nodes, validate it, then build the SGRID dataset and `FieldSet` once:

```python
import copernicusmarine
import numpy as np
import parcels

with copernicusmarine.open_dataset(
    dataset_id="cmems_mod_glo_phy_anfc_0.083deg_static",
    dataset_version="202211",
    dataset_part="bathy",
    service="static-arco",
    variables=["mask"],
    minimum_longitude=float(uo.longitude.values[0]),
    maximum_longitude=float(uo.longitude.values[-1]),
    minimum_latitude=float(uo.latitude.values[0]),
    maximum_latitude=float(uo.latitude.values[-1]),
    minimum_depth=float(uo.depth.values[0]),
    maximum_depth=float(uo.depth.values[-1]),
    coordinates_selection_method="outside",
    chunk_size_limit=1,
) as static:
    mask = (
        static["mask"]
        .sel(
            depth=uo.depth,
            latitude=uo.latitude,
            longitude=uo.longitude,
        )
        .transpose("depth", "latitude", "longitude")
        .load()
    )

required = ("depth", "latitude", "longitude")
if mask.dims != required:
    raise ValueError(f"Mask must have exactly the dimensions {required}")
for coordinate in required:
    if not np.array_equal(mask[coordinate].values, uo[coordinate].values):
        raise ValueError("Mask coordinates must match the velocity grid exactly")
    if not np.all(np.diff(mask[coordinate].values) > 0):
        raise ValueError("Mask coordinates must be strictly increasing")
if not np.all(np.isfinite(mask.values)):
    raise ValueError("Mask must not contain missing values")
if not np.all((mask.values == 0) | (mask.values == 1)):
    raise ValueError("Mask must be binary (0/1)")

sgrid = parcels.convert.copernicusmarine_to_sgrid(
    fields={"U": uo, "V": vo, "W": wo, "mask": mask}
)
fieldset = parcels.FieldSet.from_sgrid_conventions(sgrid)
fieldset.to_windowed_arrays()
```

This creates `fieldset.mask` as a static `parcels.Field` on the same grid as `fieldset.U`. Create the `ParticleSet` only after this field exists.

⚠️ The static version `202211` is used in the [included ocean example](../examples/README.md). For another velocity product or grid version, use its matching static mask.

The request bounds come from the selected velocity nodes, so they include any buffer in the velocity data, not just the particle-release area. `"outside"` includes the nodes enclosing those bounds; `.sel()` then selects the exact velocity-grid coordinates without interpolation. The code assumes the increasing one-dimensional coordinates required by these kernels and the same longitude convention in both datasets.

[`open_dataset()`](https://toolbox-docs.marine.copernicus.eu/en/stable/python-interface.html#copernicusmarine.open_dataset) opens remote data lazily. Here, `.load()` fetches the selected mask into memory before closing the dataset. No local NetCDF file is created, and no date range is needed for this static field. A large velocity domain still requires memory for its three-dimensional mask and the detector's cell classification.

## If the coordinates do not match

An exact [`.sel()`](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.sel.html) selection raises an error if a requested coordinate is absent. Check that the mask belongs to the same velocity product and grid, including all selected depth levels. Do not use nearest-neighbour selection or interpolation just to suppress the error: that would change which nodes the mask describes.

A two-dimensional bathymetry field such as `deptho` is not a substitute. Neither is a mask with one value per cell: the detector requires values at the velocity-grid nodes.

Once the `FieldSet` contains the mask field, add `FreezeFlag` to the particle class and use **advection → detector → handler** as shown in the [main README](../README.md). No separate detector-preparation call is required.
