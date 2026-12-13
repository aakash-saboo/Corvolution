import argparse
import os
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset_siamese_growth import Data, resolve_path
from losses import (
    Spangy,
    is_normal_matching_active,
    is_spectral_loss_active,
    make_spectral_absolute_weight_scheduler,
    max_configured_spectral_absolute_weight,
    nc_weight_at_epoch,
    parse_nc_weight_schedule,
    parse_spectral_absolute_weight_schedule,
)
from models.models_IO.factory import build_growth_corrector, build_velocity_model
from step_siamese_IO import data_sim_weight, train, val
from utils.brain_age_regressor import FrozenBrainAgeRegressor
from utils.utils import adjacency, custom_collate, edge_to_face, tensorboard_write_scalar

torch.autograd.set_detect_anomaly(True)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, 'CONFIGS', 'config_final.yaml')

# Sections that must be present in the YAML config (see CONFIGS/config_final.yaml).
REQUIRED_SECTIONS = (
    'train_args', 'dataset_args', 'loss_weights', 'elastic_params', 'Node_params',
    'gelu_node_params', 'siren_params', 'growth_corrector_params',
)


if __name__ == "__main__":

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    parser = argparse.ArgumentParser(description='Train SiameseNet NODE model')
    parser.add_argument(
        '--config',
        type=str,
        default=DEFAULT_CONFIG,
        help=f'Path to YAML config file (default: {DEFAULT_CONFIG})',
    )
    _cli_args = parser.parse_args()
    if not os.path.isfile(_cli_args.config):
        raise FileNotFoundError(f"Config file not found: {_cli_args.config}")

    with open(_cli_args.config, 'r') as _config_file:
        config_data = yaml.safe_load(_config_file) or {}

    for _section in REQUIRED_SECTIONS:
        if _section not in config_data:
            raise KeyError(f"Missing required section '{_section}' in {_cli_args.config}")

    train_args = config_data['train_args']
    dataset_args = config_data['dataset_args']
    loss_weights = config_data['loss_weights']
    elastic_params = config_data['elastic_params']
    Node_params = config_data['Node_params']
    gelu_node_params = config_data['gelu_node_params']
    siren_params = config_data['siren_params']
    growth_corrector_params = config_data['growth_corrector_params']
    brain_age_params = config_data.get('brain_age_params', {
        'enabled': False,
        'config_path': './EXTERNAL_DATA/brain_age_regressor/configs/pointnet.yaml',
        'checkpoint_path': (
            './EXTERNAL_DATA/brain_age_regressor/CHECKPOINTS/'
            'checkpoints_pointnet_split_curvature_lr0.001_decay0.5_withflip/best.pt'
        ),
        'loss_type': 'mse',
        'start_epoch': 0,
    })

    print(f"Loaded configuration from {_cli_args.config}")

    device = train_args['device']
    overfit = train_args['overfit']
    if overfit:
        assert train_args['batch_size'] == 1, "Batch size must be 1 for overfit"

    ######### output folder ##########
    # <checkpoint_base>/<loss-weight summary>_<ODE settings>_repeat<k>/
    checkpoint = (
        f'{train_args["checkpoint_base"]}/'
        f'nc{loss_weights["nc"]}_lap{loss_weights["lap_local"]}'
        f'_data_sim{data_sim_weight(loss_weights)}_{loss_weights.get("data_sim_metric", "chamfer")}'
        f'_ncc{loss_weights.get("ncc", 0.0)}_arap{loss_weights.get("arap_local", 0.0)}'
        f'_conformal{loss_weights.get("conformal_energy", 0.0)}'
        f'_hyperelasticity{loss_weights.get("hyperelasticity_loss", 0.0)}'
        f'_optimizer_{train_args["optimizer"]}'
        f'_nsteps{Node_params["n_steps"]}_solver{Node_params["ode_solver"]}'
        f'_n_euler_steps{Node_params["n_euler_steps"]}'
        f'_repeat{train_args["repeat_exp_index"]}'
    )
    os.makedirs(checkpoint, exist_ok=True)

    # Save the config next to the checkpoint; main_testing.py rebuilds the model from it.
    config_data = {
        'train_args': train_args,
        'dataset_args': dataset_args,
        'loss_weights': loss_weights,
        'elastic_params': elastic_params,
        'Node_params': Node_params,
        'gelu_node_params': gelu_node_params,
        'siren_params': siren_params,
        'growth_corrector_params': growth_corrector_params,
        'brain_age_params': brain_age_params,
    }
    yaml_file_path = os.path.join(checkpoint, 'config.yaml')
    with open(yaml_file_path, 'w') as yaml_file:
        yaml.dump(config_data, yaml_file, default_flow_style=False)
    print(f"Configuration saved to {yaml_file_path}")

    # TensorBoard logs
    log_dir = os.path.join(checkpoint, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # directory to save the predicted meshes
    mesh_dir = os.path.join(checkpoint, 'meshes')
    os.makedirs(mesh_dir, exist_ok=True)

    num_epochs = train_args['num_epochs']
    val_every = train_args['val_every']

    ######### data ##########
    train_dataset = Data(root=train_args['root'], folds='train', dataset_type=train_args['dataset_type'], overfit=overfit, dataset_args=dataset_args)

    ######### model ##########
    net = build_velocity_model(train_args, Node_params, gelu_node_params, siren_params)

    if train_args['load_weights']:
        checkpoint_data = torch.load(train_args['pretrained_weights_path'], map_location=device)
        # Checkpoints written before the DiffusionNet removal also hold 'diffusion_net.*' weights.
        pretrained_state = {
            k: v for k, v in checkpoint_data['model_state_dict'].items()
            if not k.startswith('diffusion_net.')
        }
        net.load_state_dict(pretrained_state)
        print("Loaded weights")

    for param in net.odefunc.parameters():
        param.requires_grad = True
    net.to(torch.device(device))

    ######### growth corrector ##########
    growth_corrector = None
    if train_args.get('use_growth_corrector', False) or train_args.get('train_growth_corrector', False):
        growth_corrector, gc_type = build_growth_corrector(growth_corrector_params)
        growth_corrector = growth_corrector.to(torch.device(device))
        if train_args.get('train_growth_corrector', False):
            for param in growth_corrector.parameters():
                param.requires_grad = True
            print("Growth corrector enabled for training")
        else:
            for param in growth_corrector.parameters():
                param.requires_grad = False
            growth_corrector.eval()
            print("Growth corrector enabled for inference only (frozen)")
        loss_weights['use_growth_corrector'] = train_args['use_growth_corrector']
        loss_weights['train_growth_corrector'] = train_args['train_growth_corrector']
        loss_weights['growth_corrector_type'] = gc_type
    else:
        loss_weights['use_growth_corrector'] = False
        loss_weights['train_growth_corrector'] = False
        print("Growth corrector disabled")

    ######### frozen brain-age regressor auxiliary loss ##########
    loss_weights.setdefault('brain_age', 0.0)
    loss_weights['brain_age_loss_type'] = brain_age_params.get('loss_type', 'mse')
    loss_weights['brain_age_start_epoch'] = brain_age_params.get('start_epoch', 0)

    brain_age_regressor = None
    if brain_age_params.get('enabled', False) and loss_weights.get('brain_age', 0.0) > 0:
        brain_age_regressor = FrozenBrainAgeRegressor(
            config_path=resolve_path(brain_age_params['config_path']),
            checkpoint_path=resolve_path(brain_age_params['checkpoint_path']),
            device=torch.device(device),
        )
        print(
            f"Brain-age regressor enabled (frozen PointNet++, weight={loss_weights['brain_age']}, "
            f"loss_type={loss_weights['brain_age_loss_type']}, "
            f"start_epoch={loss_weights['brain_age_start_epoch']}, "
            f"checkpoint={brain_age_params['checkpoint_path']})"
        )
    else:
        print("Brain-age regressor disabled")

    ######### variables for loss computation ##########
    dataloader = DataLoader(dataset=train_dataset, batch_size=train_args['batch_size'], shuffle=True, collate_fn=custom_collate)
    input_dict, target_dict, faces = next(iter(dataloader))
    faces = faces.to(device)
    e2f = edge_to_face(faces)  # for normal consistency loss
    adj_matrix_val, adj_degree_val = adjacency(faces)  # for laplacian loss
    adj_matrix = torch.concat([adj_matrix_val] * train_args['batch_size'], dim=0)
    adj_degree = adj_degree_val.repeat(train_args['batch_size'], 1, 1)
    print(f'adj_matrix.shape: {adj_matrix.shape}')
    print(f'adj_degree.shape: {adj_degree.shape}')
    loss_variables = {
        'adj_matrix': adj_matrix,
        'adj_matrix_val': adj_matrix_val,
        'adj_degree': adj_degree,
        'adj_degree_val': adj_degree_val,
        'e2f': e2f,
    }

    # Set the time step for the ODE solver: one Euler step per year of age difference.
    input_age = input_dict['age'].squeeze().numpy()
    target_age = target_dict['age'].squeeze().numpy()
    age_difference = (target_age - input_age)
    net.time = 1 / age_difference
    print(f'net.time: {net.time}')

    # ODE outputs one mesh per Euler step; NC over all states, Lap over (n_states - 1) step pairs.
    loss_variables['n_intermediate_states'] = 1 + int(1 / net.time)
    loss_variables['euler_times'] = torch.tensor(
        np.linspace(0, 1, loss_variables['n_intermediate_states']),
        dtype=torch.float32,
        device=device,
    )
    print(f'n_intermediate_states: {loss_variables["n_intermediate_states"]} (NC), '
          f'{loss_variables["n_intermediate_states"] - 1} step pairs (Lap)')

    for key in input_dict.keys():
        if isinstance(input_dict[key], torch.Tensor):
            input_dict[key] = input_dict[key].to(torch.device(device))
    for key in target_dict.keys():
        if isinstance(target_dict[key], torch.Tensor):
            target_dict[key] = target_dict[key].to(torch.device(device))

    # Prescribed face growth factors for each yearly step of the trajectory.
    Fg_dict_keys = np.linspace(input_age, target_age - 1, age_difference)
    print(f'Fg_dict_keys: {Fg_dict_keys}')
    loss_variables['Fg_list'] = [
        torch.tensor(train_dataset.Fg_dict[key]).float().unsqueeze(0).to(torch.device(device))  # (1, num_faces, 2, 2)
        for key in Fg_dict_keys
    ]
    # Cumulative growth (input age -> each intermediate age) for the
    # 'input_to_intermediate' hyperelastic reference mode.
    loss_variables['Fg_cumulative_list'] = [
        torch.tensor(train_dataset.Fg_cumulative_dict[key]).float().unsqueeze(0).to(torch.device(device))  # (1, num_faces, 2, 2)
        for key in Fg_dict_keys
    ]

    ######### SPANGY spectral-band loss ##########
    spectral_loss = None
    spectral_weight_optimizer = None
    spectral_weight_scheduler = None
    _spec_rel_w = loss_weights.get('spectral_loss_relative', 0.0)
    _spec_abs_w = loss_weights.get('spectral_loss_absolute', 0.0)
    _spec_abs_schedule = parse_spectral_absolute_weight_schedule(loss_weights)
    _spec_abs_change_epochs = {epoch for epoch, _ in _spec_abs_schedule}
    _spec_abs_max_w = max_configured_spectral_absolute_weight(loss_weights)
    if _spec_rel_w > 0 or _spec_abs_max_w > 0:
        spectral_loss = Spangy(
            mass_matrix_path=resolve_path(dataset_args['mass_matrix_path']),
            eigVal_path=resolve_path(dataset_args['eigenvalues_path']),
            eigVects_path=resolve_path(dataset_args['eigenvectors_path']),
            reference_band_power_path=resolve_path(dataset_args['reference_band_power_path']),
            absolute_band_power_path=resolve_path(dataset_args['absolute_band_power_path']),
            device=device,
        )
        _end = loss_weights.get('spectral_loss_end_epoch', -1)
        _end_msg = 'end of training' if _end < 0 else f'epoch {_end}'
        spectral_weight_optimizer, spectral_weight_scheduler = (
            make_spectral_absolute_weight_scheduler(loss_weights)
        )
        if spectral_weight_scheduler is not None:
            loss_weights['spectral_loss_absolute'] = spectral_weight_optimizer.param_groups[0]['lr']
            _abs_sched_msg = "absolute schedule=" + ", ".join(
                f"epoch {epoch}->{weight}" for epoch, weight in _spec_abs_schedule
            )
        else:
            _abs_sched_msg = f"absolute={_spec_abs_w}"
        _film_only = loss_weights.get('spectral_loss_film_only', False)
        print(
            f"Spectral loss enabled (relative={_spec_rel_w}, {_abs_sched_msg}, "
            f"start_epoch={loss_weights.get('spectral_loss_start_epoch', 0)}, "
            f"until {_end_msg}, film_only={_film_only}). "
            f"mass={tuple(spectral_loss.mass_matrix.shape)}, "
            f"eigvals={tuple(spectral_loss.eigvals.shape)}, "
            f"eigvects={tuple(spectral_loss.eigenvectors.shape)}, "
            f"reference_bands={tuple(spectral_loss.reference_band_power.shape)}, "
            f"absolute_bands={tuple(spectral_loss.absolute_band_power.shape)}"
        )
    else:
        print("Spectral loss disabled")

    _nc_schedule = parse_nc_weight_schedule(loss_weights)
    _nc_change_epochs = {milestone_epoch for milestone_epoch, _ in _nc_schedule if milestone_epoch > 0}
    if _nc_schedule:
        loss_weights['nc_default'] = float(loss_weights.get('nc', 0.0) or 0.0)
        loss_weights['nc'] = nc_weight_at_epoch(loss_weights, 1)
        print(
            "Normal consistency schedule: "
            + ", ".join(f"epoch {milestone_epoch}->{weight}" for milestone_epoch, weight in _nc_schedule)
        )

    data_dict = [(input_dict, target_dict, faces)]

    ######### optimizer ##########
    optimizer_dict = [{"params": net.odefunc.parameters(), "lr": train_args['lr']}]
    if growth_corrector is not None and train_args.get('train_growth_corrector', False):
        optimizer_dict.append(
            {"params": growth_corrector.parameters(), "lr": growth_corrector_params['lr']}
        )

    if train_args['optimizer'] == 'Adam':
        optimizer = optim.Adam(optimizer_dict)
    elif train_args['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(optimizer_dict)
    else:
        raise ValueError(f'Optimizer {train_args["optimizer"]} not supported')

    if train_args['use_scheduler']:
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[1400], gamma=0.5)
    else:
        scheduler = None

    ######### trainable hyperelastic moduli with separate optimizer ##########
    if loss_weights['hyperelasticity_loss'] > 0 and elastic_params['trainable']:
        k_bulk = nn.Parameter(torch.tensor(elastic_params['k_bulk_init'], dtype=torch.float32, device=device))
        k_shear = nn.Parameter(torch.tensor(elastic_params['k_shear_init'], dtype=torch.float32, device=device))
        optimizer_elastic = optim.Adam(
            [{"params": [k_bulk], "lr": elastic_params['lr']},
             {"params": [k_shear], "lr": elastic_params['lr']}]
        )
        print(f"Trainable hyperelastic params initialised: k_bulk={k_bulk.item():.4f}, k_shear={k_shear.item():.4f}")
    else:
        k_bulk = None
        k_shear = None
        optimizer_elastic = None
        if loss_weights['hyperelasticity_loss'] > 0:
            print(f"Hyperelastic loss active with fixed defaults: k_bulk={elastic_params['k_bulk_init']}, k_shear={elastic_params['k_shear_init']}")

    # Metrics are shown on extra text-only tqdm lines below the progress bar.
    # They are re-wrapped to the current terminal width every epoch, so no
    # metric is ever cut off, however narrow the terminal is.
    metric_line_bars = []

    def show_metrics(parts):
        width = max(20, shutil.get_terminal_size((100, 20)).columns - 1)
        lines, current = [], ''
        for part in parts:
            candidate = part if not current else f"{current} | {part}"
            if current and len(candidate) > width:
                lines.append(current)
                current = part
            else:
                current = candidate
        if current:
            lines.append(current)
        while len(metric_line_bars) < len(lines):
            metric_line_bars.append(
                tqdm(total=0, position=len(metric_line_bars) + 1,
                     bar_format='{desc}', leave=True)
            )
        for i, bar in enumerate(metric_line_bars):
            bar.set_description_str(lines[i] if i < len(lines) else '', refresh=False)
            bar.refresh()

    ######### training loop ##########
    with tqdm(range(num_epochs), desc='Training') as pbar:
        for epoch in pbar:
            current_lr = optimizer.state_dict()['param_groups'][0]['lr']
            if current_lr < 1e-6:
                pbar.set_description('Training stopped: lr < 1e-6')
                break

            # schedule conformal energy loss weight
            if loss_weights.get('use_conformal_scheduler', False):
                if epoch == 1500 or epoch == 2000:
                    loss_weights['conformal_energy'] = loss_weights['conformal_energy'] / 2
                    pbar.set_description(f"Epoch {epoch}: Decreased conformal energy loss weight to {loss_weights['conformal_energy']}")
                elif epoch == 2500:
                    loss_weights['conformal_energy'] = 0.0
                    pbar.set_description(f"Epoch {epoch}: Decreased conformal energy loss weight to {loss_weights['conformal_energy']}")

            # normal matching schedule notifications (epoch is 0-indexed; train uses epoch+1)
            if loss_weights.get('use_normal_matching', False) and loss_weights.get('use_normal_matching_schedule', False):
                train_epoch = epoch + 1
                if train_epoch == loss_weights['normal_matching_start_epoch']:
                    end = loss_weights['normal_matching_end_epoch']
                    end_msg = 'end of training' if end < 0 else f'epoch {end}'
                    pbar.set_description(
                        f"Epoch {train_epoch}: Normal matching active until {end_msg}"
                    )
                elif (
                    loss_weights['normal_matching_end_epoch'] >= 0
                    and train_epoch == loss_weights['normal_matching_end_epoch'] + 1
                ):
                    pbar.set_description(f"Epoch {train_epoch}: Normal matching schedule ended")

            # growth corrector schedule notifications (epoch is 0-indexed; train uses epoch+1)
            if train_args.get('use_growth_corrector', False) or train_args.get('train_growth_corrector', False):
                train_epoch = epoch + 1
                if train_epoch == loss_weights['growth_corrector_start_epoch']:
                    end = loss_weights.get('growth_corrector_end_epoch', -1)
                    end_msg = 'end of training' if end < 0 else f'epoch {end}'
                    pbar.set_description(
                        f"Epoch {train_epoch}: Growth corrector active until {end_msg}"
                    )
                elif (
                    loss_weights.get('growth_corrector_end_epoch', -1) >= 0
                    and train_epoch == loss_weights['growth_corrector_end_epoch'] + 1
                ):
                    pbar.set_description(f"Epoch {train_epoch}: Growth corrector schedule ended")

            # Apply scheduled absolute spectral weight before the train step.
            # The LambdaLR dummy-optimizer lr is the current weight (base lr=1).
            if spectral_weight_scheduler is not None:
                loss_weights['spectral_loss_absolute'] = spectral_weight_optimizer.param_groups[0]['lr']

            # Piecewise normal-consistency weight (1-indexed training epoch).
            if _nc_schedule:
                train_epoch = epoch + 1
                loss_weights['nc'] = nc_weight_at_epoch(loss_weights, train_epoch)
                if train_epoch in _nc_change_epochs:
                    pbar.set_description(
                        f"Epoch {train_epoch}: Normal consistency weight changed to "
                        f"{loss_weights['nc']}"
                    )

            # spectral loss schedule notifications (epoch is 0-indexed; train uses epoch+1)
            if _spec_rel_w > 0 or _spec_abs_max_w > 0:
                train_epoch = epoch + 1
                _spec_start = loss_weights.get('spectral_loss_start_epoch', 0)
                if train_epoch == _spec_start:
                    end = loss_weights.get('spectral_loss_end_epoch', -1)
                    end_msg = 'end of training' if end < 0 else f'epoch {end}'
                    pbar.set_description(
                        f"Epoch {train_epoch}: Spectral loss active until {end_msg} "
                        f"(absolute weight {loss_weights['spectral_loss_absolute']})"
                    )
                elif spectral_weight_scheduler is not None and train_epoch in _spec_abs_change_epochs:
                    pbar.set_description(
                        f"Epoch {train_epoch}: Spectral absolute weight changed to "
                        f"{loss_weights['spectral_loss_absolute']}"
                    )
                elif (
                    loss_weights.get('spectral_loss_end_epoch', -1) >= 0
                    and train_epoch == loss_weights['spectral_loss_end_epoch'] + 1
                ):
                    pbar.set_description(f"Epoch {train_epoch}: Spectral loss schedule ended")

            loss_train = train(net, optimizer, data_dict, epoch + 1, device, loss_variables, loss_weights,
                               use_MSELoss=train_args['use_MSELoss'],
                               k_bulk=k_bulk, k_shear=k_shear, optimizer_elastic=optimizer_elastic, finetune_chamfer=train_args['finetune_chamfer'],
                               growth_corrector=growth_corrector, brain_age_regressor=brain_age_regressor,
                               spectral_loss=spectral_loss)

            # Build description string with key metrics
            desc_parts = [
                f"Epoch {epoch+1}/{num_epochs}",
                f"lr={current_lr:.2e}",
                f"total={loss_train['total_loss']:.4f}",
                f"nc={loss_train['nc_loss']:.4f}",
                f"ncW={loss_weights['nc']:.4g}",
                f"data_sim={loss_train['data_sim_loss']:.6f}",
                f"lap_L={loss_train['lap_loss_local']:.4f}",
            ]

            if loss_weights.get('use_midpoint_chamfer', False) and loss_weights.get('chamfer_midpoint', 0) > 0:
                desc_parts.append(f"chMid={loss_train.get('midpoint_chamfer_loss', 0):.6f}")

            if str(loss_weights.get('data_sim_metric', 'chamfer')).lower() == 'all':
                desc_parts.insert(-1, f"ch={loss_train['data_sim_chamfer']:.6f}")
                desc_parts.insert(-1, f"swd={loss_train['data_sim_mesh_swd']:.6f}")
            elif str(loss_weights.get('data_sim_metric', 'chamfer')).lower() == 'point_mesh_face':
                desc_parts.insert(-1, f"pmf={loss_train['data_sim_point_mesh_face']:.6f}")

            if loss_train.get('hyperelasticity_loss', 0) > 0:
                desc_parts.append(f"hyper={loss_train['hyperelasticity_loss']:.4f}")

            if loss_weights.get('glass_skull', 0) > 0:
                desc_parts.append(f"glassSkull={loss_train.get('glass_skull_loss', 0):.4f}")

            if loss_weights.get('white_matter_tether', 0) > 0:
                desc_parts.append(f"wmTether={loss_train.get('white_matter_tether_loss', 0):.4f}")

            if loss_weights.get('kinetic_energy', 0) > 0:
                desc_parts.append(f"kinEnergy={loss_train.get('kinetic_energy_loss', 0):.4f}")

            if train_args.get('train_growth_corrector', False):
                desc_parts.append(f"gcorr={loss_train.get('growth_corrector_loss', 0):.4f}")
                if loss_weights.get('growth_corrector_lap', 0) > 0:
                    desc_parts.append(f"gcorr_lap={loss_train.get('growth_corrector_lap_loss', 0):.4f}")

            if loss_weights.get('brain_age', 0) > 0 and brain_age_regressor is not None:
                desc_parts.append(f"brainAge={loss_train.get('brain_age_loss', 0):.4f}")

            if is_normal_matching_active(loss_weights, epoch + 1):
                desc_parts.append(f"normMatch={loss_train.get('normal_matching_loss', 0):.4f}")

            if spectral_loss is not None and is_spectral_loss_active(loss_weights, epoch + 1):
                if _spec_rel_w > 0:
                    desc_parts.append(f"specRel={loss_train.get('spectral_loss_relative', 0):.4f}")
                if _spec_abs_max_w > 0:
                    desc_parts.append(f"specAbs={loss_train.get('spectral_loss_absolute', 0):.4f}")
                    desc_parts.append(f"specAbsW={loss_weights['spectral_loss_absolute']:.2e}")

            if k_bulk is not None:
                desc_parts.append(f"k_bulk={k_bulk.item():.3f}")
                desc_parts.append(f"k_shear={k_shear.item():.3f}")
                writer.add_scalar('hyperelastic/k_bulk', k_bulk.item(), epoch + 1)
                writer.add_scalar('hyperelastic/k_shear', k_shear.item(), epoch + 1)

            desc_parts += [
                f"ncc={loss_train['ncc_loss']:.4f}",
                f"arap={loss_train['arap_loss']:.4f}",
                f"conf={loss_train['conformal_energy_loss']:.4f}",
            ]

            # Keep the progress bar line short; wrap all metrics below it.
            pbar.set_description(desc_parts[0])
            show_metrics(desc_parts[1:])

            if spectral_weight_scheduler is not None:
                loss_train['spectral_loss_absolute_weight'] = loss_weights['spectral_loss_absolute']

            if scheduler is not None:
                scheduler.step()

            # Advance once per training epoch so LambdaLR last_epoch tracks train_epoch.
            if spectral_weight_scheduler is not None:
                spectral_weight_scheduler.step()

            # Store training loss in tensorboard
            tensorboard_write_scalar(writer, loss_train, epoch + 1, train=True)

            if (epoch + 1) % val_every == 0:

                loss_val = val(net, data_dict, epoch + 1, device, loss_variables, mesh_dir, validation=True, loss_weights=loss_weights, save_gifty=True, brain_age_regressor=brain_age_regressor, spectral_loss=spectral_loss)

                # Store validation loss in tensorboard
                tensorboard_write_scalar(writer, loss_val, epoch + 1, train=False)

                # The overfit run keeps the latest validated state as "best".
                torch.save({'epoch': epoch,
                            'model_state_dict': net.state_dict(),
                            'growth_corrector_state_dict': growth_corrector.state_dict() if growth_corrector is not None else None,
                            'optimizer_state_dict': optimizer.state_dict(),
                            'optimizer_elastic_state_dict': optimizer_elastic.state_dict() if optimizer_elastic is not None else None,
                            'loss_total': loss_val['total_loss'],
                            'loss_data_sim': loss_val['data_sim_loss'],
                            'loss_nc': loss_val['nc_loss'],
                            'loss_lap_local': loss_val['lap_loss_local'],
                            'k_bulk': k_bulk.item() if k_bulk is not None else None,
                            'k_shear': k_shear.item() if k_shear is not None else None,
                            'use_growth_corrector': train_args.get('use_growth_corrector', False),
                            'train_growth_corrector': train_args.get('train_growth_corrector', False),
                            },
                           os.path.join(checkpoint, 'checkpoint_best.pth'))

    for _bar in metric_line_bars:
        _bar.close()
    writer.close()
