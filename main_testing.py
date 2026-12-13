"""Test a trained checkpoint and write meshes, metric maps, GIFs and age predictions.

    python main_testing.py --checkpoint path/to/checkpoint_best.pth

The model architecture and all loss/dataset settings are read from the
``config.yaml`` that ``main_IO_onlyNODE.py`` saves next to the checkpoint
(or from ``--config``). Anything missing from that file falls back to
``CONFIGS/config_final.yaml``. Results go to ``<checkpoint folder>/testing``.
"""

import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import trimesh
import yaml
from torch.utils.data import DataLoader

from dataset_siamese_growth import Data, resolve_path
from losses import Spangy
from models.models_IO.factory import build_growth_corrector, build_velocity_model
from step_siamese_IO import test_IO_onlyNODE
from utils.gif_utils import (
    save_curvature_maps_gif,
    save_distortion_maps_gif,
    save_growth_corrector_maps_gif,
    save_intermediate_meshes_gif,
)
from utils.util_cotan import save_gifti_surface
from utils.utils import (
    adjacency,
    calculate_mean_curvature,
    calculate_self_intersection,
    custom_collate,
    edge_to_face,
    plot_spectral_band_power,
    save_curvature_maps,
    save_distortion_maps,
    save_growth_corrector_maps,
    visualize_trajectory,
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, 'CONFIGS', 'config_final.yaml')
BRAIN_AGE_DIR = os.path.join(REPO_ROOT, 'EXTERNAL_DATA', 'brain_age_regressor')
BRAIN_AGE_CHECKPOINT = os.path.join(
    'CHECKPOINTS', 'checkpoints_pointnet_split_curvature_lr0.001_decay0.5', 'best.pt'
)

# Config sections that are merged key-by-key over the defaults. ``loss_weights``
# is taken from the saved config as a whole (see load_config).
MERGED_SECTIONS = (
    'train_args', 'dataset_args', 'Node_params', 'gelu_node_params',
    'siren_params', 'growth_corrector_params',
)


def load_config(checkpoint_path, config_path=None):
    """Defaults from config_final.yaml, overridden by the config saved with the checkpoint."""
    with open(DEFAULT_CONFIG, 'r') as f:
        config = yaml.safe_load(f)

    if config_path is None:
        config_path = os.path.join(os.path.dirname(checkpoint_path), 'config.yaml')
    if os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            saved = yaml.safe_load(f) or {}
        for section in MERGED_SECTIONS:
            config[section].update(saved.get(section) or {})
        # Loss weights are not mixed with the defaults: the total test loss must
        # be computed with exactly the weights the checkpoint was trained with.
        if saved.get('loss_weights'):
            config['loss_weights'] = saved['loss_weights']
        print(f"Loaded model config from {config_path}")
    else:
        print(f"WARNING: no config.yaml found at {config_path}; using defaults from {DEFAULT_CONFIG}")
    return config


def analyze_trajectory(directory, num_meshes, input_mesh_path):
    """Distortion / self-intersection / curvature maps and GIFs for a folder of intermediate meshes."""
    save_distortion_maps(directory, num_meshes, log2=True)
    save_distortion_maps(directory, num_meshes, log2=False)
    calculate_self_intersection(directory, num_meshes)
    save_curvature_maps(directory, num_meshes)
    save_intermediate_meshes_gif(directory, num_meshes, input_mesh_path)
    save_distortion_maps_gif(directory, num_meshes, input_mesh_path)
    save_curvature_maps_gif(directory, num_meshes, input_mesh_path)


def save_linear_trajectory(first_mesh, last_mesh, num_meshes, save_dir):
    """Write a straight-line vertex interpolation between two meshes as intermediate_mesh_t*.obj/.surf.gii."""
    os.makedirs(save_dir, exist_ok=True)
    for i, t in enumerate(np.linspace(0, 1, num_meshes)):
        vertices = first_mesh.vertices + t * (last_mesh.vertices - first_mesh.vertices)
        trimesh.Trimesh(vertices=vertices, faces=first_mesh.faces).export(
            os.path.join(save_dir, f'intermediate_mesh_t{i}.obj')
        )
        save_gifti_surface(vertices * 100, first_mesh.faces, os.path.join(save_dir, f'intermediate_mesh_t{i}.surf.gii'))
        save_gifti_surface(vertices, first_mesh.faces, os.path.join(save_dir, f'intermediate_mesh_t{i}_notx100.surf.gii'))


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Run testing on a trained checkpoint')
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to checkpoint_best.pth (or other .pth checkpoint file)',
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Config YAML to use instead of the config.yaml next to the checkpoint',
    )
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    checkpoint_path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    device = args.device
    results_dir = os.path.join(os.path.dirname(checkpoint_path), 'testing')
    os.makedirs(results_dir, exist_ok=True)

    config = load_config(checkpoint_path, args.config)
    train_args = config['train_args']
    dataset_args = config['dataset_args']
    loss_weights = config['loss_weights']
    overfit = train_args['overfit']

    ######### data ##########
    train_dataset = Data(root=train_args['root'], folds='train', dataset_type=train_args['dataset_type'], overfit=overfit, dataset_args=dataset_args)

    ### variables for loss computation
    dataloader = DataLoader(dataset=train_dataset, batch_size=train_args['batch_size'], shuffle=True, collate_fn=custom_collate)
    input_dict, target_dict, faces = next(iter(dataloader))
    faces = faces.to(device)
    e2f = edge_to_face(faces)  # for normal consistency loss
    adj_matrix_val, adj_degree_val = adjacency(faces)  # for laplacian loss
    loss_variables = {
        'adj_matrix': torch.concat([adj_matrix_val] * train_args['batch_size'], dim=0),
        'adj_matrix_val': adj_matrix_val,
        'adj_degree': adj_degree_val.repeat(train_args['batch_size'], 1, 1),
        'adj_degree_val': adj_degree_val,
        'e2f': e2f,
    }

    # ODE step size: one Euler step per year of age difference.
    input_age = input_dict['age'].squeeze().numpy()
    target_age = target_dict['age'].squeeze().numpy()
    euler_time = 1 / (target_age - input_age)

    for key in input_dict.keys():
        if isinstance(input_dict[key], torch.Tensor):
            input_dict[key] = input_dict[key].to(torch.device(device))
    for key in target_dict.keys():
        if isinstance(target_dict[key], torch.Tensor):
            target_dict[key] = target_dict[key].to(torch.device(device))

    data_dict = [(input_dict, target_dict, faces)]

    ######### model ##########
    net = build_velocity_model(
        train_args, config['Node_params'], config['gelu_node_params'], config['siren_params']
    )
    net.to(torch.device(device))
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    # Checkpoints written before the DiffusionNet removal also hold 'diffusion_net.*' weights.
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('diffusion_net.')}
    net.load_state_dict(state_dict)

    if isinstance(ckpt, dict) and 'epoch' in ckpt:
        print(f'checkpoint epoch: {ckpt["epoch"]}')

    net.time = euler_time
    print(f'net.time: {net.time}')
    loss_variables['n_intermediate_states'] = 1 + int(1 / net.time)
    print(f'n_intermediate_states: {loss_variables["n_intermediate_states"]}')

    if input_dict.get('midpoint_vertices') is not None:
        midpoint_age = int(input_dict['midpoint_age'].reshape(-1)[0].item())
        print(
            f'Loaded midpoint mesh: age={midpoint_age}, '
            f'ODE state index={midpoint_age - int(input_age)}'
        )
    elif getattr(train_dataset, 'has_midpoint', False):
        print('Dataset CSV has midpoint columns but no midpoint mesh was loaded for this sample')

    growth_corrector = None
    if isinstance(ckpt, dict) and ckpt.get('growth_corrector_state_dict') is not None:
        growth_corrector, _ = build_growth_corrector(config['growth_corrector_params'])
        growth_corrector = growth_corrector.to(device)
        growth_corrector.load_state_dict(ckpt['growth_corrector_state_dict'])
        growth_corrector.eval()
        print('Loaded growth corrector from checkpoint')
    else:
        print('No growth_corrector_state_dict in checkpoint; skipping growth correction maps')

    ######### SPANGY spectral-band loss (for relative/absolute power plots) ##########
    spectral_loss = None
    _spectral_keys = (
        'mass_matrix_path', 'eigenvalues_path', 'eigenvectors_path',
        'reference_band_power_path', 'absolute_band_power_path',
    )
    if all(dataset_args.get(k) for k in _spectral_keys):
        spectral_loss = Spangy(
            mass_matrix_path=resolve_path(dataset_args['mass_matrix_path']),
            eigVal_path=resolve_path(dataset_args['eigenvalues_path']),
            eigVects_path=resolve_path(dataset_args['eigenvectors_path']),
            reference_band_power_path=resolve_path(dataset_args['reference_band_power_path']),
            absolute_band_power_path=resolve_path(dataset_args['absolute_band_power_path']),
            device=device,
        )
        print(
            f"Spectral loss initialized for testing. "
            f"mass={tuple(spectral_loss.mass_matrix.shape)}, "
            f"eigvals={tuple(spectral_loss.eigvals.shape)}, "
            f"eigvects={tuple(spectral_loss.eigenvectors.shape)}, "
            f"reference_bands={tuple(spectral_loss.reference_band_power.shape)}, "
            f"absolute_bands={tuple(spectral_loss.absolute_band_power.shape)}"
        )
    else:
        print('Spectral eigenpaths missing from dataset_args; skipping band-power plot')

    ######### test ##########
    loss_test = test_IO_onlyNODE(net, data_dict, 0, device, loss_variables, results_dir, validation=False, save_gifty=True, loss_weights=loss_weights)

    results_file = os.path.join(results_dir, "test_results.txt")
    with open(results_file, 'w') as f:
        f.write('Test results:\n')
        for key, value in loss_test.items():
            f.write(f'{key} = {value}\n')

    intermediate_mesh_dir = os.path.join(results_dir, 'test/output_meshes/mesh_0_0')
    input_mesh_path = os.path.join(results_dir, 'test/input_meshes/input_mesh_0_0.obj')
    num_meshes = len(glob.glob(os.path.join(intermediate_mesh_dir, '*.obj')))
    trajectory_ages = np.linspace(float(input_age), float(target_age), num_meshes)

    # Paths to the intermediate meshes, consumed by the brain-age regressor below.
    intermediate_mesh_paths_csv = os.path.join(results_dir, 'intermediate_mesh_paths.csv')
    pd.DataFrame({
        'file_paths': [os.path.join(intermediate_mesh_dir, f'intermediate_mesh_t{i}.obj') for i in range(num_meshes)]
    }).to_csv(intermediate_mesh_paths_csv, index=False)

    ######### maps and GIFs of the predicted trajectory ##########
    visualize_trajectory(intermediate_mesh_dir, num_meshes, [0, 120, 500])
    analyze_trajectory(intermediate_mesh_dir, num_meshes, input_mesh_path)

    if spectral_loss is not None:
        verts = torch.stack(
            [
                torch.tensor(trimesh.load(os.path.join(intermediate_mesh_dir, f'intermediate_mesh_t{i}.obj')).vertices,
                             dtype=torch.float32, device=device)
                for i in range(num_meshes)
            ],
            dim=0,
        )
        faces_b = faces.to(device).long()
        if faces_b.dim() == 2:
            faces_b = faces_b.unsqueeze(0)
        curv_chunks = []
        with torch.no_grad():
            for start in range(0, num_meshes, 4):
                chunk = verts[start:start + 4]
                curv_chunks.append(
                    calculate_mean_curvature(chunk, faces_b.repeat(chunk.shape[0], 1, 1)).squeeze(-1)
                )
            mean_curvature = torch.cat(curv_chunks, dim=0)
            _, relative_band_power, _, absolute_band_power = spectral_loss.calculate_loss(
                mean_curvature, return_powers=True
            )
        print(f'absolute band power: {absolute_band_power}')
        relative_plot_path = os.path.join(intermediate_mesh_dir, 'spectral_band_power.png')
        plot_spectral_band_power(
            spectral_loss.reference_band_power,
            relative_band_power,
            ages=trajectory_ages,
            save_path=relative_plot_path,
            ylabel='Relative band power',
            title='SPANGY relative band power',
        )
        print(f'Saved SPANGY relative band-power plot to {relative_plot_path}')
        absolute_plot_path = os.path.join(intermediate_mesh_dir, 'spectral_absolute_band_power.png')
        plot_spectral_band_power(
            spectral_loss.absolute_band_power,
            absolute_band_power,
            ages=trajectory_ages,
            save_path=absolute_plot_path,
            ylabel='Absolute band power',
            title='SPANGY absolute band power',
        )
        print(f'Saved SPANGY absolute band-power plot to {absolute_plot_path}')

    if growth_corrector is not None:
        with torch.no_grad():
            _, _, intermediate_meshes = net(input_dict)
        print(f'Saving growth correction shape.gii files for ages: {trajectory_ages}')
        # The growth corrector always uses the input mesh coordinates
        # (intermediate_meshes[0]); only the time conditioning varies across states.
        save_growth_corrector_maps(
            growth_corrector,
            intermediate_meshes,
            intermediate_mesh_dir,
            num_meshes,
            device=device,
            age_labels=trajectory_ages,
        )
        save_growth_corrector_maps_gif(intermediate_mesh_dir, input_mesh_path)

    ######### linear-interpolation baselines ##########
    # (1) between the first and the last predicted mesh
    first_mesh = trimesh.load(os.path.join(intermediate_mesh_dir, 'intermediate_mesh_t0.obj'))
    last_mesh = trimesh.load(os.path.join(intermediate_mesh_dir, f'intermediate_mesh_t{num_meshes-1}.obj'))
    save_dir_linear = os.path.join(intermediate_mesh_dir, 'linear_trajectory_inter0_interN')
    save_linear_trajectory(first_mesh, last_mesh, num_meshes, save_dir_linear)
    analyze_trajectory(save_dir_linear, num_meshes, input_mesh_path)

    # (2) between the INPUT and the TARGET mesh
    input_target_dir = os.path.join(results_dir, 'test')
    first_mesh = trimesh.load(os.path.join(input_target_dir, 'input_meshes/input_mesh_0_0.obj'))
    last_mesh = trimesh.load(os.path.join(input_target_dir, 'target_meshes/target_mesh_0_0.obj'))
    save_dir_linear = os.path.join(intermediate_mesh_dir, 'linear_trajectory_input_target')
    save_linear_trajectory(first_mesh, last_mesh, num_meshes, save_dir_linear)
    analyze_trajectory(save_dir_linear, num_meshes, input_mesh_path)

    ######### brain-age prediction along the predicted trajectory ##########
    # Uses the regressor vendored in EXTERNAL_DATA/brain_age_regressor.
    age_prediction_csv = os.path.join(intermediate_mesh_dir, 'age_prediction.csv')
    # DiffCurvature (imported by the regressor) lives in the repository root.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [REPO_ROOT, os.environ.get('PYTHONPATH')])))
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluate",
            "--config", os.path.join(BRAIN_AGE_DIR, "configs", "pointnet.yaml"),
            "--checkpoint", os.path.join(BRAIN_AGE_DIR, BRAIN_AGE_CHECKPOINT),
            "--predict_csv", intermediate_mesh_paths_csv,
            "--output", age_prediction_csv,
        ],
        cwd=BRAIN_AGE_DIR,
        env=env,
    )
    if completed.returncode != 0:
        print(f'WARNING: brain-age prediction failed (exit code {completed.returncode})')
    else:
        print(f'Saved brain-age predictions to {age_prediction_csv}')
