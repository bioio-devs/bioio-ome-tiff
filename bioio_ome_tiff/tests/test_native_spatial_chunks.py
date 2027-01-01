"""Synthetic TIFF regressions for native spatial reads without fixture downloads."""

from pathlib import Path
from typing import Any

import cloudpickle
import numpy as np
import pytest
import tifffile
from tifffile.zarr import ZarrTiffStore
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype

from bioio_ome_tiff import Reader


@pytest.mark.parametrize(
    "storage, expected_y, expected_x",
    [
        ({"tile": (16, 16)}, (16, 16, 3), (16, 16, 11)),
        ({"rowsperstrip": 12}, (12, 12, 11), (43,)),
    ],
)
def test_spatial_chunks_follow_tiff_storage(
    tmp_path: Path,
    storage: dict[str, Any],
    expected_y: tuple[int, ...],
    expected_x: tuple[int, ...],
) -> None:
    path = tmp_path / "native.ome.tiff"
    data = np.arange(35 * 43, dtype=np.uint16).reshape(35, 43)
    tifffile.imwrite(path, data, ome=True, compression="deflate", **storage)

    reader = Reader(path, native_spatial_chunks=True)
    array = reader.get_image_dask_data("YX")
    assert array.chunks == (expected_y, expected_x)
    np.testing.assert_array_equal(array[1:18, 2:20].compute(), data[1:18, 2:20])
    np.testing.assert_array_equal(array.compute(), data)
    # Dask graphs must remain serializable without a live TIFF/Zarr store.
    serialized_array = cloudpickle.loads(cloudpickle.dumps(array))
    np.testing.assert_array_equal(serialized_array[-3:, -4:].compute(), data[-3:, -4:])

    legacy = Reader(path).get_image_dask_data("YX")
    assert legacy.chunks == ((35,), (43,))
    np.testing.assert_array_equal(legacy.compute(), data)


def test_native_chunks_preserve_other_axis_grouping(tmp_path: Path) -> None:
    path = tmp_path / "multidimensional.ome.tiff"
    data = np.arange(2 * 3 * 2 * 35 * 43, dtype=np.uint16).reshape(2, 3, 2, 35, 43)
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TCZYX"},
        tile=(16, 16),
        compression="deflate",
    )
    r = Reader(path, chunk_dims=["C"], native_spatial_chunks=True)
    array = r.get_image_dask_data("TCZYX")
    assert array.chunks == ((1, 1), (3,), (1, 1), (16, 16, 3), (16, 16, 11))
    np.testing.assert_array_equal(
        array[1, :, 0, 15:18, 29:36].compute(), data[1, :, 0, 15:18, 29:36]
    )
    np.testing.assert_array_equal(array.compute(), data)
    np.testing.assert_array_equal(r.data, data)


@pytest.mark.parametrize("planarconfig", ["contig", "separate"])
def test_native_chunks_rgb(tmp_path: Path, planarconfig: str) -> None:
    path = tmp_path / "rgb.ome.tiff"
    data = np.arange(35 * 43 * 3, dtype=np.uint8).reshape(35, 43, 3)
    stored = data if planarconfig == "contig" else np.moveaxis(data, -1, 0)
    axes = "YXS" if planarconfig == "contig" else "SYX"
    tifffile.imwrite(
        path,
        stored,
        ome=True,
        photometric="rgb",
        planarconfig=planarconfig,
        metadata={"axes": axes},
        tile=(16, 16),
        compression="deflate",
    )
    array = Reader(path, native_spatial_chunks=True).get_image_dask_data("YXS")
    assert array.chunks == ((16, 16, 3), (16, 16, 11), (3,))
    np.testing.assert_array_equal(
        array[17:21, 30:37, 1].compute(), data[17:21, 30:37, 1]
    )
    np.testing.assert_array_equal(array.compute(), data)


def test_native_chunks_multiple_scenes_and_pyramid(tmp_path: Path) -> None:
    path = tmp_path / "scenes.ome.tiff"
    data1 = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64)
    data2 = np.arange(40 * 56, dtype=np.uint16).reshape(40, 56)
    with tifffile.TiffWriter(path, ome=True) as tiff:
        tiff.write(data1, subifds=1, tile=(16, 16))
        tiff.write(data1[::2, ::2], subfiletype=1, tile=(16, 16))
        tiff.write(data2, tile=(32, 32))

    reader = Reader(path, native_spatial_chunks=True)
    first = reader.get_image_dask_data("YX")
    assert first.chunks == ((16, 16, 16), (16, 16, 16, 16))
    reader.set_scene(1)
    second = reader.get_image_dask_data("YX")
    assert second.chunks == ((32, 8), (32, 24))
    np.testing.assert_array_equal(second.compute(), data2)
    # Previously obtained lazy arrays must retain their original scene.
    np.testing.assert_array_equal(first.compute(), data1)


def test_one_pixel_crop_fetches_only_one_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    path = tmp_path / "large.ome.tiff"
    shape = (256, 384)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    tifffile.imwrite(path, data, ome=True, tile=(64, 64), compression="deflate")
    array = Reader(path, native_spatial_chunks=True).get_image_dask_data("YX")

    original_get = ZarrTiffStore.get
    decoded_chunk_sizes: list[int] = []

    async def track_get(
        store: ZarrTiffStore,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        result = await original_get(store, key, prototype, byte_range)
        # Zarr metadata keys differ between tifffile releases; neither v2
        # dot-prefixed metadata nor v3 zarr.json is pixel data.
        if result is not None and not key.startswith(".") and key != "zarr.json":
            decoded_chunk_sizes.append(len(result))
        return result

    monkeypatch.setattr(ZarrTiffStore, "get", track_get)
    assert array[77, 142].compute(scheduler="synchronous") == data[77, 142]
    assert decoded_chunk_sizes == [64 * 64 * data.dtype.itemsize]
