#!/usr/bin/env python
# -*- coding: utf-8 -*-
from datetime import timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest
import tifffile
from bioio_base import dimensions, exceptions, test_utilities
from ome_types import OME, model

from bioio_ome_tiff import Reader
from bioio_ome_tiff.writers import OmeTiffWriter

from .conftest import LOCAL_RESOURCES_DIR


@pytest.mark.parametrize(
    "filename, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dtype, "
    "expected_dims_order, "
    "expected_channel_names, "
    "expected_physical_pixel_sizes",
    [
        (
            "s_1_t_1_c_1_z_1.ome.tiff",
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 325, 475),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Bright"],
            (None, 1.0833333333333333, 1.0833333333333333),
        ),
        (
            "s_1_t_1_c_10_z_1.ome.tiff",
            "Image:0",
            ("Image:0",),
            (1, 10, 1, 1736, 1776),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [f"C:{i}" for i in range(10)],  # This is the actual metadata
            (None, None, None),
        ),
        (
            # This is actually an OME-TIFF file
            # Shows we don't just work off of extensions
            # But the content of the file
            "s_1_t_1_c_2_z_1_RGB.tiff",
            "Image:0",
            ("Image:0",),
            (1, 2, 1, 32, 32, 3),
            np.uint8,
            dimensions.DEFAULT_DIMENSION_ORDER_WITH_SAMPLES,
            ["Channel:0:0", "Channel:0:1"],
            (None, None, None),
        ),
        (
            "s_3_t_1_c_3_z_5.ome.tiff",
            "Image:0",
            ("Image:0", "Image:1", "Image:2"),
            (1, 3, 5, 325, 475),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["EGFP", "TaRFP", "Bright"],
            (1.0, 1.0833333333333333, 1.0833333333333333),
        ),
        (
            "s_3_t_1_c_3_z_5.ome.tiff",
            "Image:1",
            ("Image:0", "Image:1", "Image:2"),
            (1, 3, 5, 325, 475),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["EGFP", "TaRFP", "Bright"],
            (1.0, 1.0833333333333333, 1.0833333333333333),
        ),
        (
            "s_3_t_1_c_3_z_5.ome.tiff",
            "Image:2",
            ("Image:0", "Image:1", "Image:2"),
            (1, 3, 5, 325, 475),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["EGFP", "TaRFP", "Bright"],
            (1.0, 1.0833333333333333, 1.0833333333333333),
        ),
        pytest.param(
            "example.txt",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.UnsupportedFileFormatError),
        ),
        pytest.param(
            "s_1_t_1_c_2_z_1.lif",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.UnsupportedFileFormatError),
        ),
        pytest.param(
            "s_1_t_1_c_1_z_1.ome.tiff",
            "Image:1",
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=IndexError),
        ),
        pytest.param(
            "s_3_t_1_c_3_z_5.ome.tiff",
            "Image:3",
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=IndexError),
        ),
    ],
)
def test_ome_tiff_reader(
    filename: str,
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dtype: np.dtype,
    expected_dims_order: str,
    expected_channel_names: List[str],
    expected_physical_pixel_sizes: Tuple[float, float, float],
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Run checks
    test_utilities.run_image_file_checks(
        ImageContainer=Reader,
        image=uri,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
        expected_dims_order=expected_dims_order,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=expected_physical_pixel_sizes,
        expected_metadata_type=OME,
    )


@pytest.mark.parametrize(
    "filename, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dtype, "
    "expected_dims_order, "
    "expected_channel_names, "
    "expected_physical_pixel_sizes",
    [
        (
            "pre-variance-cfe.ome.tiff",
            "Image:0",
            ("Image:0",),
            (1, 9, 65, 600, 900),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [
                "Bright_2",
                "EGFP",
                "CMDRP",
                "H3342",
                "SEG_STRUCT",
                "SEG_Memb",
                "SEG_DNA",
                "CON_Memb",
                "CON_DNA",
            ],
            (0.29, 0.10833333333333334, 0.10833333333333334),
        ),
        (
            "variance-cfe.ome.tiff",
            "Image:0",
            ("Image:0",),
            (1, 9, 65, 600, 900),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [
                "CMDRP",
                "EGFP",
                "H3342",
                "Bright_2",
                "SEG_STRUCT",
                "SEG_Memb",
                "SEG_DNA",
                "CON_Memb",
                "CON_DNA",
            ],
            (0.29, 0.10833333333333332, 0.10833333333333332),
        ),
        (
            "actk.ome.tiff",
            "Image:0",
            ("Image:0",),
            (1, 6, 65, 233, 345),
            np.float64,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [
                "nucleus_segmentation",
                "membrane_segmentation",
                "dna",
                "membrane",
                "structure",
                "brightfield",
            ],
            (0.29, 0.29, 0.29),
        ),
    ],
)
def test_ome_tiff_reader_large_files(
    filename: str,
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dtype: np.dtype,
    expected_dims_order: str,
    expected_channel_names: List[str],
    expected_physical_pixel_sizes: Tuple[float, float, float],
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Run checks
    test_utilities.run_image_file_checks(
        ImageContainer=Reader,
        image=uri,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
        expected_dims_order=expected_dims_order,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=expected_physical_pixel_sizes,
        expected_metadata_type=OME,
    )


@pytest.mark.parametrize(
    "filename, first_scene_id, first_scene_shape, second_scene_id, second_scene_shape",
    [
        (
            "s_3_t_1_c_3_z_5.ome.tiff",
            "Image:0",
            (1, 3, 5, 325, 475),
            "Image:1",
            (1, 3, 5, 325, 475),
        ),
        (
            "s_3_t_1_c_3_z_5.ome.tiff",
            "Image:1",
            (1, 3, 5, 325, 475),
            "Image:2",
            (1, 3, 5, 325, 475),
        ),
    ],
)
def test_multi_scene_ome_tiff_reader(
    filename: str,
    first_scene_id: str,
    first_scene_shape: Tuple[int, ...],
    second_scene_id: str,
    second_scene_shape: Tuple[int, ...],
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Run checks
    test_utilities.run_multi_scene_image_read_checks(
        ImageContainer=Reader,
        image=uri,
        first_scene_id=first_scene_id,
        first_scene_shape=first_scene_shape,
        first_scene_dtype=np.dtype(np.uint16),
        second_scene_id=second_scene_id,
        second_scene_shape=second_scene_shape,
        second_scene_dtype=np.dtype(np.uint16),
    )


@pytest.mark.parametrize(
    "filename, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dtype, "
    "expected_dims_order, "
    "expected_channel_names, "
    "expected_physical_pixel_sizes",
    [
        # TODO:
        # Select a different level besides level 0
        # TiffReader / Reader defaults to reading level 0
        (
            "variable_scene_shape_first_scene_pyramid.ome.tiff",
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 3, 1, 6184, 7712),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["EGFP", "mCher", "PGC"],
            (None, 0.9082107048835328, 0.9082107048835328),
        ),
        (
            "variable_scene_shape_first_scene_pyramid.ome.tiff",
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 1, 1, 2030, 422),
            np.uint8,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:1:0"],
            (None, 0.9082107048835328, 0.9082107048835328),
        ),
    ],
)
def test_multi_resolution_ome_tiff_reader(
    filename: str,
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dtype: np.dtype,
    expected_dims_order: str,
    expected_channel_names: List[str],
    expected_physical_pixel_sizes: Tuple[float, float, float],
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Run checks
    test_utilities.run_image_file_checks(
        ImageContainer=Reader,
        image=uri,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
        expected_dims_order=expected_dims_order,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=expected_physical_pixel_sizes,
        expected_metadata_type=OME,
    )


@pytest.mark.parametrize(
    "filename",
    [
        # Pipline 4 is valid, :tada:
        "pipeline-4.ome.tiff",
        # Some of our test files are valid, :tada:
        "s_1_t_1_c_1_z_1.ome.tiff",
        "s_3_t_1_c_3_z_5.ome.tiff",
        # A lot of our files aren't valid, :upside-down-smiley:
        # These files have invalid schema / layout
        # but recently ome-types default settings are more lenient!
        "3d-cell-viewer.ome.tiff",
        "pre-variance-cfe.ome.tiff",
        "variance-cfe.ome.tiff",
    ],
)
def test_known_errors_without_cleaning(filename: str) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    Reader(uri, clean_metadata=False, fs_kwargs=dict(anon=True))


@pytest.mark.parametrize(
    "filename",
    [
        "image_stack_tpzc_50tp_2p_5z_3c_512k_1_MMStack_2-Pos000_000.ome.tif",
    ],
)
def test_micromanager_ome_tiff_main_file(filename: str) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # MicroManager will split up multi-scene image sets into multiple files
    # tifffile will then read in all of the scenes at once when it detects
    # the file is a micromanager file set
    # resulting in this single file truly only containing the binary for a
    # single scene but containing the metadata for all files in the set
    # and, while this file only contains the binary for itself, tifffile will
    # read the image data for the linked files

    # Run image read checks on the first scene
    # (this files binary data)
    test_utilities.run_image_file_checks(
        ImageContainer=Reader,
        image=uri,
        set_scene="Image:0",
        expected_scenes=("Image:0", "Image:1"),
        expected_current_scene="Image:0",
        expected_shape=(50, 3, 5, 256, 256),
        expected_dtype=np.dtype(np.uint16),
        expected_dims_order=dimensions.DEFAULT_DIMENSION_ORDER,
        expected_channel_names=["Cy5", "DAPI", "FITC"],
        expected_physical_pixel_sizes=(1.75, 2.0, 2.0),
        expected_metadata_type=OME,
    )


@pytest.mark.parametrize(
    "filename",
    [
        "actk.ome.tiff",
    ],
)
def test_ome_metadata(filename: str) -> None:
    # Get full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Init image
    img = Reader(uri)

    # Test the transform
    assert isinstance(img.ome_metadata, OME)


@pytest.mark.parametrize(
    "filename",
    [
        "image_stack_tpzc_50tp_2p_5z_3c_512k_1_MMStack_2-Pos000_000.ome.tif",
    ],
)
def test_micromanager_metadata(filename: str) -> None:
    # Get full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Init image
    img = Reader(uri)
    metadata = img.micromanager_metadata

    # Test the transform
    assert isinstance(metadata, dict)
    assert 278 not in metadata  # non-mm keys do not exist
    assert metadata["ChNames"] == ["Cy5", "DAPI", "FITC"]
    assert metadata["MicroManagerVersion"] == "2.0.0-gamma1-20201209"


@pytest.mark.parametrize(
    "planes, expected_time_coords",
    [
        # Planes without DeltaT
        (
            [model.Plane(the_t=t, the_c=0, the_z=0, position_x=1.0) for t in range(3)],
            [0, 1, 2],
        ),
        # Planes for only some of the timepoints
        ([model.Plane(the_t=0, the_c=0, the_z=0, delta_t=0.0)], [0, 1, 2]),
        # Planes listed out of order
        (
            [
                model.Plane(the_t=t, the_c=0, the_z=0, delta_t=5.0 * t)
                for t in (2, 0, 1)
            ],
            [0, 5, 10],
        ),
        # DeltaT in milliseconds
        (
            [
                model.Plane(
                    the_t=t,
                    the_c=0,
                    the_z=0,
                    delta_t=500.0 * t,
                    delta_t_unit=model.UnitsTime.MILLISECOND,
                )
                for t in range(3)
            ],
            [0, 0.5, 1.0],
        ),
    ],
)
def test_time_coords_from_planes(
    tmp_path: Path, planes: List[model.Plane], expected_time_coords: List[float]
) -> None:
    pixels = model.Pixels(
        dimension_order="XYZCT",
        type="uint8",
        size_t=3,
        size_c=1,
        size_z=1,
        size_y=4,
        size_x=4,
        channels=[model.Channel(id="Channel:0:0", samples_per_pixel=1)],
        tiff_data_blocks=[model.TiffData(plane_count=3)],
        planes=planes,
    )
    ome = OME(images=[model.Image(id="Image:0", pixels=pixels)])
    path = tmp_path / "planes.ome.tiff"
    tifffile.imwrite(
        path,
        np.zeros((3, 4, 4), dtype=np.uint8),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TYX"},
    )
    tifffile.tiffcomment(path, ome.to_xml().encode())

    img = Reader(path)

    np.testing.assert_array_equal(
        img.xarray_dask_data.coords[dimensions.DimensionNames.Time].values,
        expected_time_coords,
    )


@pytest.mark.parametrize(
    "time_increment, time_increment_unit, expected_time_interval",
    [
        # A unit of None leaves TimeIncrementUnit out of the XML (OME default: s)
        (None, None, None),
        (None, model.UnitsTime.SECOND, None),
        (2.5, None, timedelta(seconds=2.5)),
        (2.5, model.UnitsTime.SECOND, timedelta(seconds=2.5)),
        (250.0, model.UnitsTime.MILLISECOND, timedelta(milliseconds=250)),
        (1.5, model.UnitsTime.MINUTE, timedelta(seconds=90)),
    ],
)
def test_time_interval(
    tmp_path: Path,
    time_increment: Optional[float],
    time_increment_unit: Optional[model.UnitsTime],
    expected_time_interval: Optional[timedelta],
) -> None:
    unit_kwargs = (
        {}
        if time_increment_unit is None
        else {"time_increment_unit": time_increment_unit}
    )
    pixels = model.Pixels(
        dimension_order="XYZCT",
        type="uint8",
        size_t=3,
        size_c=1,
        size_z=1,
        size_y=4,
        size_x=4,
        channels=[model.Channel(id="Channel:0:0", samples_per_pixel=1)],
        tiff_data_blocks=[model.TiffData(plane_count=3)],
        time_increment=time_increment,
        **unit_kwargs,
    )
    ome = OME(images=[model.Image(id="Image:0", pixels=pixels)])
    path = tmp_path / "time_increment.ome.tiff"
    tifffile.imwrite(
        path,
        np.zeros((3, 4, 4), dtype=np.uint8),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TYX"},
    )
    tifffile.tiffcomment(path, ome.to_xml().encode())

    img = Reader(path)

    assert img.time_interval == expected_time_interval
    if expected_time_interval is not None:
        seconds = expected_time_interval.total_seconds()
        assert img.scale.T == seconds
        np.testing.assert_allclose(
            img.xarray_dask_data.coords[dimensions.DimensionNames.Time].values,
            [0, seconds, 2 * seconds],
        )


@pytest.mark.parametrize(
    "shape, dim_order",
    [
        ((1, 7), "YX"),
        ((6, 1), "YX"),
        ((1, 1), "YX"),
        ((5, 1, 7), "TYX"),
        ((2, 3, 6, 1), "CZYX"),
        ((1, 7, 3), "YXS"),
    ],
)
def test_single_pixel_height_or_width(
    tmp_path: Path, shape: Tuple[int, ...], dim_order: str
) -> None:
    data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    path = tmp_path / "single_pixel.ome.tiff"
    OmeTiffWriter.save(data, path, dim_order=dim_order)

    reader = Reader(path)

    np.testing.assert_array_equal(reader.get_image_data(dim_order), data)
    np.testing.assert_array_equal(reader.get_image_dask_data(dim_order).compute(), data)
