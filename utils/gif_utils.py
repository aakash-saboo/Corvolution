import glob
import os

import nibabel as nib
import numpy as np
import pyvista as pv
import trimesh
from natsort import natsorted

DEFAULT_FPS = 2.5


def _ensure_offscreen():
    try:
        pv.start_xvfb()
    except (OSError, RuntimeError):
        pass


def _swap_mesh_axes(vertices):
    """Swap x/z, then swap y/x on the result: (x, y, z) -> (y, z, x)."""
    swapped = vertices[:, [2, 1, 0]]
    swapped = swapped[:, [1, 0, 2]]
    return swapped


def _transform_mesh(mesh):
    transformed = mesh.copy()
    transformed.vertices = _swap_mesh_axes(np.asarray(transformed.vertices, dtype=np.float64))
    return transformed


def _trimesh_to_polydata(mesh):
    faces = np.hstack(
        [np.full((mesh.faces.shape[0], 1), 3), mesh.faces]
    ).astype(np.int64).ravel()
    return pv.PolyData(mesh.vertices, faces)


def _load_reference_mesh(input_mesh_path):
    mesh = trimesh.load(input_mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return _transform_mesh(mesh)


def _load_shape_scalars(shape_path):
    gii = nib.load(shape_path)
    return np.asarray(gii.darrays[0].data, dtype=np.float32).reshape(-1)


def _camera_position_from_mesh(mesh, distance_scale=2.2):
    center = mesh.vertices.mean(axis=0)
    extent = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    radius = float(np.linalg.norm(extent))
    if radius <= 0:
        radius = 1.0
    return [
        (center[0], center[1], center[2] + radius * distance_scale),
        (center[0], center[1], center[2]),
        (0.0, 1.0, 0.0),
    ]


def _polydata_with_fold_shading(poly):
    """Bake multi-light normal shading into vertex scalars to reveal sulcal folds."""
    poly = poly.compute_normals(
        cell_normals=False,
        point_normals=True,
        consistent_normals=True,
        auto_orient_normals=True,
    )
    normals = np.asarray(poly.point_normals, dtype=np.float64)
    lights = (
        (0.55, np.array([0.4, 0.2, 1.0])),
        (0.30, np.array([-0.6, 0.3, 0.2])),
        (0.15, np.array([0.1, -1.0, 0.2])),
    )
    shading = np.zeros(poly.n_points, dtype=np.float64)
    for weight, direction in lights:
        direction = direction / np.linalg.norm(direction)
        shading += weight * (normals @ direction)
    shading = (shading - shading.min()) / (shading.max() - shading.min() + 1e-8)
    poly['fold_shading'] = shading.astype(np.float32)
    return poly


def _add_fold_visible_mesh(plotter, mesh):
    poly = _trimesh_to_polydata(mesh) if isinstance(mesh, trimesh.Trimesh) else mesh.copy()
    poly = _polydata_with_fold_shading(poly)
    plotter.enable_eye_dome_lighting()
    plotter.add_mesh(
        poly,
        scalars='fold_shading',
        cmap='gray',
        clim=(0.0, 1.0),
        show_scalar_bar=False,
        smooth_shading=True,
        ambient=0.08,
        diffuse=0.85,
        specular=0.45,
        specular_power=25,
    )


def _clim_from_scalars(scalars, use_percentile):
    if use_percentile:
        vmin = float(np.nanpercentile(scalars, 2))
        vmax = float(np.nanpercentile(scalars, 98))
    else:
        vmin = float(np.nanmin(scalars))
        vmax = float(np.nanmax(scalars))
    if vmin == vmax:
        vmin -= 1e-6
        vmax += 1e-6
    return vmin, vmax


def _write_mesh_gif(
    gif_path,
    frames,
    reference_mesh,
    fps=DEFAULT_FPS,
    window_size=(900, 700),
    cmap='coolwarm',
    clim=None,
    clim_per_frame=None,
    mesh_color=None,
    title_prefix=None,
    show_mesh_folds=False,
):
    """Render mesh frames to a GIF.

    Each frame is either:
      - a scalar array (painted on the reference mesh topology), or
      - a trimesh.Trimesh / pv.PolyData geometry to display directly.
    """
    _ensure_offscreen()
    os.makedirs(os.path.dirname(gif_path) or '.', exist_ok=True)

    ref_poly = _trimesh_to_polydata(reference_mesh)
    camera_position = _camera_position_from_mesh(reference_mesh)

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.open_gif(gif_path, fps=fps)

    for frame_idx, frame in enumerate(frames):
        plotter.clear()
        if isinstance(frame, np.ndarray):
            frame_clim = clim
            if clim_per_frame is not None:
                frame_clim = clim_per_frame[frame_idx]
            poly = ref_poly.copy()
            poly['scalars'] = frame
            plotter.add_mesh(
                poly,
                scalars='scalars',
                cmap=cmap,
                clim=frame_clim,
                show_scalar_bar=True,
                smooth_shading=True,
            )
        elif isinstance(frame, trimesh.Trimesh):
            if show_mesh_folds:
                _add_fold_visible_mesh(plotter, frame)
            else:
                plotter.add_mesh(
                    _trimesh_to_polydata(frame),
                    color=mesh_color or 'lightgray',
                    smooth_shading=True,
                )
        else:
            if show_mesh_folds:
                _add_fold_visible_mesh(plotter, frame)
            else:
                plotter.add_mesh(
                    frame,
                    color=mesh_color or 'lightgray',
                    smooth_shading=True,
                )

        if title_prefix is not None:
            plotter.add_text(f'{title_prefix} t={frame_idx}', font_size=10)

        plotter.camera_position = camera_position
        plotter.write_frame()

    plotter.close()
    print(f"GIF saved to {gif_path}")


def _write_scalar_map_gifs(
    gif_path_stem,
    frames,
    reference_mesh,
    fps,
    cmap,
    title_prefix,
):
    percentile_clims = [_clim_from_scalars(frame, use_percentile=True) for frame in frames]
    full_clims = [_clim_from_scalars(frame, use_percentile=False) for frame in frames]

    _write_mesh_gif(
        f'{gif_path_stem}_percentile.gif',
        frames,
        reference_mesh,
        fps=fps,
        cmap=cmap,
        clim_per_frame=percentile_clims,
        title_prefix=f'{title_prefix} (p2-p98)',
    )
    _write_mesh_gif(
        f'{gif_path_stem}_full.gif',
        frames,
        reference_mesh,
        fps=fps,
        cmap=cmap,
        clim_per_frame=full_clims,
        title_prefix=f'{title_prefix} (full range)',
    )


def save_intermediate_meshes_gif(directory, num_meshes, input_mesh_path, fps=DEFAULT_FPS):
    """Animate intermediate .obj meshes and save a GIF in ``directory``."""
    reference_mesh = _load_reference_mesh(input_mesh_path)
    frames = []
    for i in range(num_meshes):
        mesh_path = os.path.join(directory, f'intermediate_mesh_t{i}.obj')
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(f'Missing intermediate mesh: {mesh_path}')
        frames.append(_transform_mesh(trimesh.load(mesh_path, process=False)))

    gif_path = os.path.join(directory, 'intermediate_meshes.gif')
    _write_mesh_gif(
        gif_path,
        frames,
        reference_mesh,
        fps=fps,
        title_prefix='mesh',
        show_mesh_folds=True,
    )


def save_curvature_maps_gif(directory, num_meshes, input_mesh_path, fps=DEFAULT_FPS):
    """Animate curvature shape.gii maps on the transformed input mesh."""
    reference_mesh = _load_reference_mesh(input_mesh_path)
    frames = []
    for i in range(num_meshes):
        shape_path = os.path.join(directory, f'curvature_t{i}.shape.gii')
        if not os.path.isfile(shape_path):
            raise FileNotFoundError(f'Missing curvature map: {shape_path}')
        frames.append(_load_shape_scalars(shape_path))

    gif_path_stem = os.path.join(directory, 'curvature_maps')
    _write_scalar_map_gifs(
        gif_path_stem,
        frames,
        reference_mesh,
        fps=fps,
        cmap='magma',
        title_prefix='curvature',
    )


def save_distortion_maps_gif(directory, num_meshes, input_mesh_path, fps=DEFAULT_FPS):
    """Animate distortion shape.gii maps on the transformed input mesh."""
    reference_mesh = _load_reference_mesh(input_mesh_path)
    distortion_root = os.path.join(directory, 'distortion_maps')
    if not os.path.isdir(distortion_root):
        print(f'No distortion_maps folder found at {distortion_root}; skipping distortion GIFs')
        return

    for map_kind in ('input_to_intermediate', 'consecutive'):
        for scale_kind in ('log2', 'linear'):
            map_dir = os.path.join(distortion_root, map_kind, scale_kind)
            if not os.path.isdir(map_dir):
                continue

            shape_files = natsorted(glob.glob(os.path.join(map_dir, 'distortion_map_*.shape.gii')))
            if not shape_files:
                print(f'No distortion maps found in {map_dir}; skipping')
                continue

            frames = [_load_shape_scalars(path) for path in shape_files]
            gif_path_stem = os.path.join(
                map_dir,
                f'distortion_maps_{map_kind}_{scale_kind}',
            )
            _write_scalar_map_gifs(
                gif_path_stem,
                frames,
                reference_mesh,
                fps=fps,
                cmap='coolwarm',
                title_prefix=f'distortion {map_kind}',
            )


def save_growth_corrector_maps_gif(directory, input_mesh_path, fps=DEFAULT_FPS):
    """Animate growth corrector shape.gii maps on the transformed input mesh."""
    reference_mesh = _load_reference_mesh(input_mesh_path)
    maps_dir = os.path.join(directory, 'growth_corrector_maps')
    if not os.path.isdir(maps_dir):
        print(f'No growth_corrector_maps folder found at {maps_dir}; skipping growth GIFs')
        return

    series_patterns = (
        ('growth_correction_t*.shape.gii', 'growth_correction_maps', 'growth correction'),
        ('growth_correction_a_t*.shape.gii', 'growth_correction_maps_a', 'growth correction a'),
        ('growth_correction_b_t*.shape.gii', 'growth_correction_maps_b', 'growth correction b'),
    )

    created_any = False
    for glob_pattern, stem_name, title_prefix in series_patterns:
        shape_files = natsorted(glob.glob(os.path.join(maps_dir, glob_pattern)))
        if not shape_files:
            continue

        frames = [_load_shape_scalars(path) for path in shape_files]
        gif_path_stem = os.path.join(maps_dir, stem_name)
        _write_scalar_map_gifs(
            gif_path_stem,
            frames,
            reference_mesh,
            fps=fps,
            cmap='viridis',
            title_prefix=title_prefix,
        )
        created_any = True

    if not created_any:
        print(f'No growth correction maps found in {maps_dir}; skipping growth GIFs')
