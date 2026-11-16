# Load the wet mask from Copernicus Marine Service

The freeze detector needs a **static mask at the velocity-grid nodes**, with `1` for wet nodes and `0` for non-wet nodes. It uses the eight corner values to classify each interpolation cell.

Load the mask once, after creating your velocity `fieldset` and before calling `pset.execute()`.

## If you already have the mask

If `bathymetry["mask"]` already covers exactly the same nodes as `fieldset.U.grid`, all you need is:

```python
fieldset.add_context("mask", bathymetry["mask"])
```

This exposes the array to the kernels; it does not download data. The detector checks the coordinates and binary values, then prepares the cell classification on its first call. Keep the mask and grid unchanged afterwards.

## Load mask from Copernicus Marine

This example is for the regular-grid currents of [Global Ocean Physics Analysis and Forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/services). Its static dataset, `cmems_mod_glo_phy_anfc_0.083deg_static`, provides the mask in the `bathy` part. Other products may require a different dataset and mask.

Use the same Python environment as your simulation, with `copernicusmarine` installed. If you have not configured your Copernicus Marine credentials, run this once interactively:

```python
import copernicusmarine

copernicusmarine.login()
```

With your velocity `fieldset` already available, copy this block into your simulation before creating or executing the particle set:

```python
import copernicusmarine

grid = fieldset.U.grid

with copernicusmarine.open_dataset(
    dataset_id="cmems_mod_glo_phy_anfc_0.083deg_static",
    dataset_version="202211",
    dataset_part="bathy",
    service="static-arco",
    variables=["mask"],
    minimum_longitude=float(grid.lon[0]),
    maximum_longitude=float(grid.lon[-1]),
    minimum_latitude=float(grid.lat[0]),
    maximum_latitude=float(grid.lat[-1]),
    minimum_depth=float(grid.depth[0]),
    maximum_depth=float(grid.depth[-1]),
    coordinates_selection_method="outside",
    chunk_size_limit=1,
) as static:
    mask = (
        static["mask"]
        .sel(
            depth=grid.depth,
            latitude=grid.lat,
            longitude=grid.lon,
        )
        .transpose("depth", "latitude", "longitude")
        .load()
    )

fieldset.add_context("mask", mask)
```

⚠️ The static version `202211` is used in the [included ocean example](../examples/README.md). For another velocity product or grid version, use its matching static mask.

The request bounds come directly from the velocity grid, so they include any buffer already present in your `fieldset`, not just the particle-release area. `"outside"` includes the nodes enclosing those bounds; `.sel()` then selects the exact velocity-grid coordinates without interpolation. The code assumes the increasing one-dimensional coordinates required by these kernels and the same longitude convention in both datasets.

[`open_dataset()`](https://toolbox-docs.marine.copernicus.eu/en/stable/python-interface.html#copernicusmarine.open_dataset) opens remote data lazily. Here, `.load()` fetches the selected mask into memory before closing the dataset. No local NetCDF file is created, and no date range is needed for this static field. A large velocity domain still requires memory for its three-dimensional mask and the detector's cell classification.

## If the coordinates do not match

An exact [`.sel()`](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.sel.html) selection raises an error if a requested coordinate is absent. Check that the mask belongs to the same velocity product and grid, including all selected depth levels. Do not use nearest-neighbour selection or interpolation just to suppress the error: that would change which nodes the mask describes.

The detector expects an `xarray.DataArray` with dimensions `depth`, `latitude`, and `longitude`, binary values and no missing values. A two-dimensional bathymetry field such as `deptho` is not a substitute.

Once the mask is attached, use **advection → detector → handler** as shown in the [main README](../README.md). No separate detector-preparation call is required.
