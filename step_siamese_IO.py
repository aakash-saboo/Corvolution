import os
from collections import defaultdict

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from nibabel.gifti import GiftiDataArray, GiftiImage
from pytorch3d.loss import point_mesh_face_distance
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes, Pointclouds
from tqdm import tqdm

from losses import (
    NCC_loss,
    arap_energy_exact,
    bidirectional_normal_matching_loss,
    brain_age_trajectory_loss,
    conformal_energy_exact,
    get_neigh,
    glass_skull_loss,
    hyperelasticity_loss,
    is_normal_matching_active,
    is_spectral_loss_active,
    kinetic_energy,
    mesh_swd_loss,
    midpoint_chamfer_loss,
    white_matter_tether_loss,
)
from models.models_IO.growth_corrector import (
    apply_growth_correction,
    growth_corrector_l2_loss,
    growth_corrector_laplacian_loss,
    vertex_to_face_correction,
)
from models.models_IO.growth_corrector_anisotropic import (
    apply_growth_correction_anisotropic,
    growth_corrector_l2_loss as growth_corrector_aniso_l2_loss,
    growth_corrector_laplacian_loss as growth_corrector_aniso_laplacian_loss,
    vertex_to_face_ab,
)
from utils.chamfer_loss import chamfer_distance
from utils.util_cotan import save_gifti_surface
from utils.utils import calculate_mean_curvature, compute_face_normal_batched


########################################################################
# Data-similarity term (final ODE surface vs target)
########################################################################

DATA_SIM_METRICS = ('chamfer', 'mesh_swd', 'all', 'point_mesh_face')


def data_sim_weight(loss_weights):
    """Weight on the final-surface vs target similarity term.

    Old configs called it ``chamfer``; ``data_sim`` takes precedence when present.
    """
    if 'data_sim' in loss_weights:
        return loss_weights['data_sim']
    return loss_weights.get('chamfer', 0.0)


def data_sim_metric(loss_weights):
    return str(loss_weights.get('data_sim_metric', 'chamfer')).lower()


def _chamfer_data_sim(pred_verts, target_verts, faces, point_weights, finetune_chamfer, epoch):
    if finetune_chamfer:
        num_samples = 500000 if epoch >= 1500 else 150000
        face_idx = faces.to(device=pred_verts.device)
        output_mesh = Meshes(verts=pred_verts, faces=face_idx)
        target_mesh = Meshes(verts=target_verts, faces=face_idx)
        output_points = sample_points_from_meshes(output_mesh, num_samples=num_samples)
        target_points = sample_points_from_meshes(target_mesh, num_samples=num_samples)
        return chamfer_distance(output_points, target_points)[0]
    return chamfer_distance(
        pred_verts,
        target_verts,
        x_point_weights=point_weights,
        y_point_weights=point_weights,
    )[0]


def _mesh_swd_data_sim(pred_verts, target_verts, faces, loss_weights):
    n_samples = loss_weights.get('data_sim_n_samples', None)
    if n_samples in (None, '', 'null'):
        n_samples = None
    else:
        n_samples = int(n_samples)
    face_idx = faces.to(device=pred_verts.device)
    return mesh_swd_loss(
        pred_verts,
        face_idx,
        target_verts,
        face_idx,
        n_proj=int(loss_weights.get('data_sim_n_proj', 100)),
        p=loss_weights.get('data_sim_p', 2),
        mode=str(loss_weights.get('data_sim_mode', 'varifold')),
        n_samples=n_samples,
    )


def _point_mesh_face_data_sim(pred_verts, target_verts, faces, loss_weights):
    """pytorch3d point_mesh_face_distance between the predicted and target surfaces.

    Each call measures point->nearest-face and face->nearest-point distances
    between one Meshes and one Pointclouds. With data_sim_pmf_symmetric (default
    True) both pairings are evaluated and averaged:
      (pred mesh, target points) and (target mesh, pred points).
    Points are the mesh vertices, or surface samples when data_sim_pmf_n_samples
    is set. Gradients flow into the predicted vertices only.
    """
    batch = pred_verts.shape[0]
    face_idx = faces.to(device=pred_verts.device)
    if face_idx.shape[0] == 1 and batch > 1:
        face_idx = face_idx.expand(batch, -1, -1)
    n_samples = loss_weights.get('data_sim_pmf_n_samples', None)
    n_samples = None if n_samples in (None, '', 'null') else int(n_samples)
    symmetric = bool(loss_weights.get('data_sim_pmf_symmetric', True))
    min_area = float(loss_weights.get('data_sim_pmf_min_triangle_area', 1e-12))

    pred_mesh = Meshes(verts=pred_verts, faces=face_idx)
    target_mesh = Meshes(verts=target_verts, faces=face_idx)
    if n_samples is None:
        pred_points, target_points = pred_verts, target_verts
    else:
        pred_points = sample_points_from_meshes(pred_mesh, num_samples=n_samples)
        target_points = sample_points_from_meshes(target_mesh, num_samples=n_samples)

    loss = point_mesh_face_distance(
        pred_mesh, Pointclouds(points=target_points), min_triangle_area=min_area
    )
    if symmetric:
        loss_rev = point_mesh_face_distance(
            target_mesh, Pointclouds(points=pred_points), min_triangle_area=min_area
        )
        loss = 0.5 * (loss + loss_rev)
    return loss


def final_surface_data_sim(
    pred_verts,
    target_verts,
    faces,
    loss_weights,
    point_weights=None,
    finetune_chamfer=False,
    epoch=0,
):
    """Similarity between the final intermediate surface and the target mesh.

    Returns (total, chamfer_term, mesh_swd_term, point_mesh_face_term).
    Unused terms are None.
    loss_weights['data_sim_metric']:
      chamfer         - vertex Chamfer, or dense surface samples when finetune_chamfer is set
      mesh_swd        - sliced Wasserstein on the two triangle meshes (mesh_swd_loss)
      all             - chamfer + mesh_swd; total is their sum
      point_mesh_face - pytorch3d point_mesh_face_distance (standalone; not part of 'all')
    """
    metric = data_sim_metric(loss_weights)
    if metric not in DATA_SIM_METRICS:
        raise ValueError(
            f"data_sim_metric must be one of {DATA_SIM_METRICS}, got {metric!r}"
        )
    chamfer_term = (
        _chamfer_data_sim(pred_verts, target_verts, faces, point_weights, finetune_chamfer, epoch)
        if metric in ('chamfer', 'all') else None
    )
    swd_term = (
        _mesh_swd_data_sim(pred_verts, target_verts, faces, loss_weights)
        if metric in ('mesh_swd', 'all') else None
    )
    pmf_term = (
        _point_mesh_face_data_sim(pred_verts, target_verts, faces, loss_weights)
        if metric == 'point_mesh_face' else None
    )
    if pmf_term is not None:
        total = pmf_term
    elif chamfer_term is None:
        total = swd_term
    elif swd_term is None:
        total = chamfer_term
    else:
        total = chamfer_term + swd_term
    return total, chamfer_term, swd_term, pmf_term


########################################################################
# Regularisers on the ODE trajectory
########################################################################

def mesh_normal_consistency_loss(verts, faces, e2f):
    """Normal consistency on a single mesh state (B, N, 3)."""
    face_normals = compute_face_normal_batched(verts, faces)
    return (1 - face_normals[:, e2f].prod(-2).sum(-1)).mean()


def displacement_laplacian_loss(displacement, adj_matrix, adj_degree):
    """Uniform graph Laplacian energy on a displacement field (B, N, 3)."""
    v_lap = displacement - adj_matrix.bmm(displacement) / adj_degree
    return (v_lap ** 2).sum(-1).mean()


def intermediate_nc_lap_losses(
    intermediate_meshes,
    faces,
    loss_variables,
    use_val_adj=False,
):
    """
    NC: averaged over all ODE trajectory states.
    Laplacian: averaged over per-step displacements between consecutive intermediate meshes
    (same pair indexing as conformal / hyperelastic).

    intermediate_meshes: [T, B, N, 3] from odeint.
    """
    device = intermediate_meshes.device
    e2f = loss_variables['e2f']
    if use_val_adj:
        adj_matrix = loss_variables['adj_matrix_val']
        adj_degree = loss_variables['adj_degree_val']
    else:
        adj_matrix = loss_variables['adj_matrix']
        adj_degree = loss_variables['adj_degree']

    n_states = len(intermediate_meshes)
    nc_accum = torch.tensor(0.0, device=device)
    for idx in range(n_states):
        nc_accum = nc_accum + mesh_normal_consistency_loss(intermediate_meshes[idx], faces, e2f)

    n_steps = n_states - 1
    if n_steps > 0:
        lap_accum = torch.tensor(0.0, device=device)
        for idx in range(1, n_states):
            step_disp = intermediate_meshes[idx] - intermediate_meshes[idx - 1]
            lap_accum = lap_accum + displacement_laplacian_loss(step_disp, adj_matrix, adj_degree)
        lap_loss = lap_accum / n_steps
    else:
        lap_loss = torch.tensor(0.0, device=device)

    return nc_accum / n_states, lap_loss


########################################################################
# Small shared helpers
########################################################################

def _zero(device):
    return torch.tensor(0.0, device=device)


def _item(value):
    """``value.item()`` that maps an unused (None) term to 0.0."""
    return 0.0 if value is None else value.item()


def _mean_curvature(verts, faces):
    """Mean curvature of a batch of meshes sharing one topology; verts (B, N, 3), faces (1, F, 3)."""
    return calculate_mean_curvature(verts, faces.repeat(verts.shape[0], 1, 1).to(verts.device))


def _odefunc_time_film(net):
    """Locate the time-FiLM MLP on SIREN (``odefunc.net.time_film``) or GELU (``odefunc.time_film``)."""
    odefunc = getattr(net, 'odefunc', None)
    if odefunc is None:
        return None
    film = getattr(odefunc, 'time_film', None)
    if film is not None:
        return film
    inner = getattr(odefunc, 'net', None)
    return getattr(inner, 'time_film', None) if inner is not None else None


def _trajectory_spectral_losses(spectral_loss, intermediate_meshes, faces, chunk_size=4):
    """SPANGY (relative, absolute) loss with the ODE intermediate meshes as the batch."""
    verts = intermediate_meshes.squeeze(1)
    curv_chunks = []
    for start in range(0, verts.shape[0], chunk_size):
        chunk = verts[start:start + chunk_size]
        curv_chunks.append(
            calculate_mean_curvature(chunk, faces.repeat(chunk.shape[0], 1, 1)).squeeze(-1)
        )
    return spectral_loss.calculate_loss(torch.cat(curv_chunks, dim=0))


def _midpoint_loss(intermediate_meshes, input_dict):
    return midpoint_chamfer_loss(
        intermediate_meshes,
        input_dict.get('midpoint_vertices'),
        input_dict.get('midpoint_age'),
        input_dict['age'],
    )


def _eval_mesh_dirs(mesh_dir, validation):
    """Create and return (input, output, target) mesh directories for a val/test pass."""
    sub = 'validation' if validation else 'test'
    dirs = tuple(
        os.path.join(mesh_dir, sub, name)
        for name in ('input_meshes', 'output_meshes', 'target_meshes')
    )
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs


def _save_shape_gii(curvature, path):
    array = GiftiDataArray(
        data=curvature.cpu().squeeze().numpy().astype(np.float32), intent=11, datatype=16
    )
    nib.save(GiftiImage(darrays=[array]), path)


def _save_input_output_target(
    epoch, i, input_dict, target_dict, outputs, faces, dirs, save_gifty
):
    """Write input/output/target meshes (.obj), their mean-curvature maps (.shape.gii) and optionally .surf.gii."""
    input_mesh_dir, output_mesh_dir, target_mesh_dir = dirs
    faces_np = faces[0].cpu().numpy()
    named = (
        ('input', input_dict['vertices'], input_mesh_dir),
        ('output', outputs, output_mesh_dir),
        ('target', target_dict['vertices'], target_mesh_dir),
    )
    for name, verts, out_dir in named:
        _save_shape_gii(
            _mean_curvature(verts, faces),
            os.path.join(out_dir, f'{name}_curvature_{epoch}_{i}.shape.gii'),
        )
        trimesh.Trimesh(verts[0].cpu().numpy(), faces_np).export(
            os.path.join(out_dir, f'{name}_mesh_{epoch}_{i}.obj')
        )
    if save_gifty:
        for name, verts, out_dir in named:
            save_gifti_surface(
                verts[0].cpu().numpy() * 100, faces_np,
                os.path.join(out_dir, f'{name}_mesh_{epoch}_{i}.surf.gii'),
            )


########################################################################
# Training
########################################################################

def train(net, optimizer, data_dict, epoch, device, loss_variables, loss_weights, use_MSELoss=False, k_bulk=None, k_shear=None, optimizer_elastic=None, finetune_chamfer=False, growth_corrector=None, brain_age_regressor=None, spectral_loss=None):
    net.odefunc.train()

    # The growth corrector is active (both usage and training) only for
    # growth_corrector_start_epoch <= epoch <= growth_corrector_end_epoch (inclusive).
    # Set growth_corrector_end_epoch to -1 for no upper bound.
    gc_start = loss_weights.get('growth_corrector_start_epoch', 0)
    gc_end = loss_weights.get('growth_corrector_end_epoch', -1)
    gc_active = epoch >= gc_start and (gc_end < 0 or epoch <= gc_end)
    use_growth_corrector_now = loss_weights.get('use_growth_corrector', False) and gc_active
    train_growth_corrector_now = loss_weights.get('train_growth_corrector', False) and gc_active

    if growth_corrector is not None:
        if use_growth_corrector_now and train_growth_corrector_now:
            growth_corrector.train()
        else:
            growth_corrector.eval()

    for param in net.odefunc.parameters():
        assert param.requires_grad, "odefunc parameters should have requires_grad=True"

    running = defaultdict(float)

    for input_dict, target_dict, faces in data_dict:

        optimizer.zero_grad()
        if optimizer_elastic is not None:
            optimizer_elastic.zero_grad()
        outputs, displacement, intermediate_meshes = net(input_dict)

        ############## NC + LAP (averaged over ODE intermediate states) ##############
        if loss_weights['nc'] > 0 or loss_weights['lap_local'] > 0:
            nc_loss_inter, lap_loss_inter = intermediate_nc_lap_losses(
                intermediate_meshes,
                faces,
                loss_variables,
            )
        else:
            nc_loss_inter = _zero(device)
            lap_loss_inter = _zero(device)
        nc_loss = nc_loss_inter if loss_weights['nc'] > 0 else _zero(device)
        lap_loss_local = lap_loss_inter if loss_weights['lap_local'] > 0 else _zero(device)

        ############## NCC: output curvature vs INPUT curvature ##############
        if loss_weights.get('ncc', 0.0) > 0:
            ncc_loss = NCC_loss(_mean_curvature(outputs, faces), _mean_curvature(input_dict['vertices'], faces)).mean()
        else:
            ncc_loss = _zero(device)

        # NCC loss between deformed surface curvature and TARGET curvature.
        # Activated only after ncc_deformed_target_start_epoch epochs.
        if loss_weights.get('ncc_deformed_target', 0.0) > 0 and epoch >= loss_weights.get('ncc_deformed_target_start_epoch', 0):
            ncc_deformed_target_loss = NCC_loss(
                _mean_curvature(outputs, faces), _mean_curvature(target_dict['vertices'], faces)
            ).mean()
        else:
            ncc_deformed_target_loss = _zero(device)

        ############## DATA SIMILARITY (final surface vs target) ##############
        if loss_weights.get('curvature_weighted_chamfer', False) and epoch < 1000:
            # Curvature-weighted chamfer: target curvature normalised to weights in [1, 10].
            curv_target = _mean_curvature(target_dict['vertices'], faces)
            curv_min = curv_target.min(dim=1, keepdim=True)[0]
            curv_max = curv_target.max(dim=1, keepdim=True)[0]
            weights = 1 + 9 * (curv_target - curv_min) / (curv_max - curv_min)  # (B, N, 1)
        else:
            weights = None

        data_sim_chamfer = data_sim_swd = data_sim_pmf = None
        if use_MSELoss and data_sim_metric(loss_weights) == 'chamfer':
            data_sim_loss = F.mse_loss(outputs, target_dict['vertices'])
        else:
            data_sim_loss, data_sim_chamfer, data_sim_swd, data_sim_pmf = final_surface_data_sim(
                outputs, target_dict['vertices'], faces, loss_weights,
                point_weights=weights, finetune_chamfer=finetune_chamfer, epoch=epoch,
            )

        ############## ARAP (batch size 1 only) ##############
        if loss_weights.get('arap_local', 0.0) > 0 and outputs.shape[0] == 1:
            arap_loss = arap_energy_exact(input_dict['vertices'].squeeze(0), outputs.squeeze(0), get_neigh(faces.squeeze(0)).to(device))
        else:
            arap_loss = _zero(device)

        ############## CONFORMAL ENERGY ##############
        if loss_weights.get('conformal_energy', 0.0) > 0:
            neigh = get_neigh(faces.squeeze(0)).to(device)
            conformal_loss_accum = torch.tensor(0.0, device=device)
            n_conformal_steps = len(intermediate_meshes) - 1
            for idx in range(1, len(intermediate_meshes)):
                conformal_loss_accum += conformal_energy_exact(
                    intermediate_meshes[idx].squeeze(0),
                    intermediate_meshes[idx - 1].squeeze(0),
                    neigh,
                )
            conformal_energy_loss = conformal_loss_accum / n_conformal_steps
        else:
            conformal_energy_loss = _zero(device)

        ############## HYPERELASTICITY (with optional growth corrector) ##############
        growth_corrector_l2_loss_val = _zero(device)
        growth_corrector_lap_loss_val = _zero(device)
        F_tensor = None
        if loss_weights.get('hyperelasticity_loss', 0.0) > 0:
            hyperelas_loss_accum = torch.tensor(0.0, device=device)
            n_steps = len(intermediate_meshes) - 1  # number of (prev, next) pairs
            # Reference configuration mode for the hyperelastic energy.
            #   'consecutive'           -> mesh[idx-1] -> mesh[idx], per-step Fg.
            #   'input_to_intermediate' -> mesh[0] (input) -> mesh[idx],
            #                              cumulative Fg from input to mesh[idx].
            hyper_ref = loss_weights.get('hyperelasticity_reference', 'consecutive')
            if hyper_ref == 'input_to_intermediate':
                Fg_source_list = loss_variables.get('Fg_cumulative_list')
            else:
                Fg_source_list = loss_variables.get('Fg_list')
            use_gc = (
                use_growth_corrector_now
                and growth_corrector is not None
                and Fg_source_list is not None
            )
            euler_times = loss_variables.get('euler_times')
            for idx in range(1, len(intermediate_meshes)):
                Fg_step = Fg_source_list[idx - 1] if Fg_source_list is not None else None
                # Reference (previous) mesh for this pair.
                if hyper_ref == 'input_to_intermediate':
                    prev_mesh = intermediate_meshes[0]
                else:
                    prev_mesh = intermediate_meshes[idx - 1]
                if use_gc:
                    if euler_times is not None:
                        step_t = euler_times[idx]
                    else:
                        step_t = float(idx) / max(n_steps, 1)
                    # The growth corrector always uses the INPUT mesh coordinates
                    # (the same fixed positions at every time point); only the
                    # time conditioning varies across steps.
                    vertex_corr = growth_corrector(input_dict['vertices'], step_t)
                    gc_type = loss_weights.get('growth_corrector_type', 'isotropic')
                    if gc_type == 'anisotropic':
                        face_a, face_b = vertex_to_face_ab(vertex_corr, faces.squeeze(0))
                        Fg_step = apply_growth_correction_anisotropic(Fg_step, face_a, face_b)
                        if train_growth_corrector_now:
                            growth_corrector_l2_loss_val = growth_corrector_l2_loss_val + growth_corrector_aniso_l2_loss(vertex_corr)
                            if loss_weights.get('growth_corrector_lap', 0.0) > 0:
                                growth_corrector_lap_loss_val = growth_corrector_lap_loss_val + growth_corrector_aniso_laplacian_loss(
                                    vertex_corr,
                                    loss_variables['adj_matrix'],
                                    loss_variables['adj_degree'],
                                )
                    else:
                        face_corr = vertex_to_face_correction(vertex_corr, faces.squeeze(0))
                        Fg_step = apply_growth_correction(Fg_step, face_corr)
                        if train_growth_corrector_now:
                            growth_corrector_l2_loss_val = growth_corrector_l2_loss_val + growth_corrector_l2_loss(vertex_corr)
                            if loss_weights.get('growth_corrector_lap', 0.0) > 0:
                                growth_corrector_lap_loss_val = growth_corrector_lap_loss_val + growth_corrector_laplacian_loss(
                                    vertex_corr,
                                    loss_variables['adj_matrix'],
                                    loss_variables['adj_degree'],
                                )
                hyper_kwargs = dict(k_bulk=k_bulk, k_shear=k_shear)
                if Fg_step is not None:
                    step_loss, F_tensor = hyperelasticity_loss(
                        faces.squeeze(0), intermediate_meshes[idx], prev_mesh, Fg_step, **hyper_kwargs
                    )
                else:
                    step_loss, F_tensor = hyperelasticity_loss(
                        faces.squeeze(0), intermediate_meshes[idx], prev_mesh, **hyper_kwargs
                    )
                hyperelas_loss_accum += step_loss
            hyperelas_loss = hyperelas_loss_accum / n_steps
            if use_gc and train_growth_corrector_now and n_steps > 0:
                growth_corrector_l2_loss_val = growth_corrector_l2_loss_val / n_steps
                if loss_weights.get('growth_corrector_lap', 0.0) > 0:
                    growth_corrector_lap_loss_val = growth_corrector_lap_loss_val / n_steps
        else:
            hyperelas_loss = _zero(device)

        if train_growth_corrector_now:
            growth_corrector_loss = (
                loss_weights.get('growth_corrector', 0.0) * growth_corrector_l2_loss_val
                + loss_weights.get('growth_corrector_lap', 0.0) * growth_corrector_lap_loss_val
            )
        else:
            growth_corrector_loss = _zero(device)

        ######## F-loss ###################################################
        # Compute whenever the loss is active OR spectate_F_loss is set (passive monitoring).
        # F_tensor is only available when hyperelasticity_loss > 0, so guard on that.
        f_loss_active = loss_weights.get('F_loss', 0.0) > 0
        f_loss_spectate = loss_weights.get('spectate_F_loss', False) and loss_weights.get('hyperelasticity_loss', 0.0) > 0
        if f_loss_active or f_loss_spectate:
            F_loss = torch.linalg.norm(torch.det(F_tensor) - 1, 1).mean()
        else:
            F_loss = _zero(device)

        ######## NORMAL MATCHING (deformed vs target at end of Euler integration) ######
        if is_normal_matching_active(loss_weights, epoch):
            normal_matching_loss = bidirectional_normal_matching_loss(
                outputs,
                target_dict['vertices'],
                faces,
                abs_cosine=loss_weights.get('normal_matching_abs_cosine', False),
            )
            normal_matching_weight = loss_weights.get('normal_matching', 0.0)
        else:
            normal_matching_loss = _zero(device)
            normal_matching_weight = 0.0

        ######## GLASS-SKULL PENALTY (all ODE intermediate states) ################
        if loss_weights.get('glass_skull', 0.0) > 0:
            glass_skull_loss_val = glass_skull_loss(
                intermediate_meshes,
                bounds=loss_weights.get('glass_skull_bounds', 1.0),
            )
        else:
            glass_skull_loss_val = _zero(device)

        ######## WHITE-MATTER TETHER (radial expansion of step displacement) ######
        if loss_weights.get('white_matter_tether', 0.0) > 0:
            white_matter_tether_loss_val = white_matter_tether_loss(intermediate_meshes)
        else:
            white_matter_tether_loss_val = _zero(device)

        ######## KINETIC ENERGY (path length over ODE trajectory) #################
        if loss_weights.get('kinetic_energy', 0.0) > 0:
            kinetic_energy_loss_val = kinetic_energy(intermediate_meshes)
        else:
            kinetic_energy_loss_val = _zero(device)

        ######## MIDPOINT CHAMFER ################################################
        if loss_weights.get('use_midpoint_chamfer', False) and loss_weights.get('chamfer_midpoint', 0.0) > 0:
            midpoint_chamfer_loss_val = _midpoint_loss(intermediate_meshes, input_dict)
        else:
            midpoint_chamfer_loss_val = _zero(device)

        ######## BRAIN-AGE REGRESSOR (all ODE intermediate states) ################
        if (
            brain_age_regressor is not None
            and loss_weights.get('brain_age', 0.0) > 0
            and epoch >= loss_weights.get('brain_age_start_epoch', 0)
        ):
            brain_age_loss_val = brain_age_trajectory_loss(
                intermediate_meshes,
                faces,
                input_dict['age'],
                brain_age_regressor,
                loss_type=loss_weights.get('brain_age_loss_type', 'mse'),
            )
        else:
            brain_age_loss_val = _zero(device)

        ######## SPECTRAL / SPANGY (ODE intermediate meshes as the loss batch) ######
        if spectral_loss is not None and is_spectral_loss_active(loss_weights, epoch):
            spectral_loss_val_relative, spectral_loss_val_absolute = _trajectory_spectral_losses(
                spectral_loss, intermediate_meshes, faces
            )
        else:
            spectral_loss_val_relative = _zero(device)
            spectral_loss_val_absolute = _zero(device)

        spectral_term = (
            loss_weights.get('spectral_loss_relative', 0.0) * spectral_loss_val_relative
            + loss_weights.get('spectral_loss_absolute', 0.0) * spectral_loss_val_absolute
        )

        total_loss = (
            loss_weights['nc'] * nc_loss
            + loss_weights['lap_local'] * lap_loss_local
            + data_sim_weight(loss_weights) * data_sim_loss
            + loss_weights.get('ncc', 0.0) * ncc_loss
            + loss_weights.get('arap_local', 0.0) * arap_loss
            + loss_weights.get('conformal_energy', 0.0) * conformal_energy_loss
            + loss_weights.get('hyperelasticity_loss', 0.0) * hyperelas_loss
            + loss_weights.get('ncc_deformed_target', 0.0) * ncc_deformed_target_loss
            + loss_weights.get('F_loss', 0.0) * F_loss
            + normal_matching_weight * normal_matching_loss
            + growth_corrector_loss
            + loss_weights.get('glass_skull', 0.0) * glass_skull_loss_val
            + loss_weights.get('white_matter_tether', 0.0) * white_matter_tether_loss_val
            + loss_weights.get('kinetic_energy', 0.0) * kinetic_energy_loss_val
            + loss_weights.get('chamfer_midpoint', 0.0) * midpoint_chamfer_loss_val
            + loss_weights.get('brain_age', 0.0) * brain_age_loss_val
            + spectral_term
        )

        if loss_weights.get('spectral_loss_film_only', False):
            # Spectral gradients go only to the time-FiLM MLP; everything else
            # is back-propagated from the remaining terms.
            other_loss = total_loss - spectral_term
            film_module = _odefunc_time_film(net)
            film_params = (
                [p for p in film_module.parameters() if p.requires_grad]
                if film_module is not None else []
            )
            if spectral_term.requires_grad and film_params:
                film_grads = torch.autograd.grad(
                    spectral_term, film_params, retain_graph=True, allow_unused=True
                )
                for param, grad in zip(film_params, film_grads):
                    if grad is None:
                        continue
                    param.grad = grad if param.grad is None else param.grad + grad
                if other_loss.requires_grad:
                    other_loss.backward()
            else:
                if spectral_term.requires_grad and not film_params:
                    print(
                        "WARNING: spectral_loss_film_only=True but no trainable time-FiLM "
                        "was found on odefunc; applying spectral grads to all odefunc params"
                    )
                total_loss.backward()
        else:
            total_loss.backward()
        optimizer.step()
        if optimizer_elastic is not None:
            optimizer_elastic.step()

        running['nc_loss'] += nc_loss.item()
        running['lap_loss_local'] += lap_loss_local.item()
        running['data_sim_loss'] += data_sim_loss.item()
        running['data_sim_chamfer'] += _item(data_sim_chamfer)
        running['data_sim_mesh_swd'] += _item(data_sim_swd)
        running['data_sim_point_mesh_face'] += _item(data_sim_pmf)
        running['total_loss'] += total_loss.item()
        running['ncc_loss'] += ncc_loss.item()
        running['arap_loss'] += arap_loss.item()
        running['conformal_energy_loss'] += conformal_energy_loss.item()
        running['hyperelasticity_loss'] += hyperelas_loss.item()
        running['ncc_deformed_target_loss'] += ncc_deformed_target_loss.item()
        running['F_loss'] += F_loss.item()
        running['normal_matching_loss'] += normal_matching_loss.item()
        running['growth_corrector_loss'] += growth_corrector_loss.item()
        running['growth_corrector_l2_loss'] += growth_corrector_l2_loss_val.item()
        running['growth_corrector_lap_loss'] += growth_corrector_lap_loss_val.item()
        running['glass_skull_loss'] += glass_skull_loss_val.item()
        running['white_matter_tether_loss'] += white_matter_tether_loss_val.item()
        running['kinetic_energy_loss'] += kinetic_energy_loss_val.item()
        running['midpoint_chamfer_loss'] += midpoint_chamfer_loss_val.item()
        running['brain_age_loss'] += brain_age_loss_val.item()
        running['spectral_loss_relative'] += spectral_loss_val_relative.item()
        running['spectral_loss_absolute'] += spectral_loss_val_absolute.item()

    # Mean over the (single-sample) data_dict.
    return {name: value / len(data_dict) for name, value in running.items()}


########################################################################
# Validation (during training)
########################################################################

def val(net, data_dict, epoch, device, loss_variables, mesh_dir, validation=False, save_gifty=False, loss_weights=None, brain_age_regressor=None, spectral_loss=None):
    net.eval()
    running = defaultdict(float)
    dirs = _eval_mesh_dirs(mesh_dir, validation)

    with torch.no_grad():

        for i, (input_dict, target_dict, faces) in tqdm(enumerate(data_dict), desc=str(epoch)):

            outputs, displacement, intermediate_meshes = net(input_dict)

            if loss_weights['nc'] > 0 or loss_weights['lap_local'] > 0:
                nc_loss_inter, lap_loss_inter = intermediate_nc_lap_losses(
                    intermediate_meshes,
                    faces,
                    loss_variables,
                    use_val_adj=True,
                )
            else:
                nc_loss_inter = _zero(device)
                lap_loss_inter = _zero(device)

            nc_loss = nc_loss_inter if loss_weights['nc'] > 0 else _zero(device)
            lap_loss_displacement = lap_loss_inter if loss_weights['lap_local'] > 0 else _zero(device)

            data_sim_loss, data_sim_chamfer, data_sim_swd, data_sim_pmf = final_surface_data_sim(
                outputs, target_dict['vertices'], faces, loss_weights,
            )

            curv_output = _mean_curvature(outputs, faces)
            curv_input = _mean_curvature(input_dict['vertices'], faces)
            ncc_loss = NCC_loss(curv_output, curv_input).mean()

            # NCC loss between deformed surface curvature and target curvature (activated after ncc_deformed_target_start_epoch).
            if loss_weights.get('ncc_deformed_target', 0.0) > 0 and epoch >= loss_weights.get('ncc_deformed_target_start_epoch', 0):
                curv_target = _mean_curvature(target_dict['vertices'], faces)
                ncc_deformed_target_loss = NCC_loss(curv_output, curv_target).mean()
            else:
                ncc_deformed_target_loss = _zero(device)

            if loss_weights.get('arap_local', 0.0) > 0 and outputs.shape[0] == 1:
                arap_loss = arap_energy_exact(input_dict['vertices'].squeeze(0), outputs.squeeze(0), get_neigh(faces.squeeze(0)).to(device))
            else:
                arap_loss = _zero(device)

            if is_normal_matching_active(loss_weights, epoch):
                normal_matching_loss = bidirectional_normal_matching_loss(
                    outputs,
                    target_dict['vertices'],
                    faces,
                    abs_cosine=loss_weights.get('normal_matching_abs_cosine', False),
                )
                normal_matching_weight = loss_weights.get('normal_matching', 0.0)
            else:
                normal_matching_loss = _zero(device)
                normal_matching_weight = 0.0

            if loss_weights.get('use_midpoint_chamfer', False) and loss_weights.get('chamfer_midpoint', 0.0) > 0:
                midpoint_chamfer_loss_val = _midpoint_loss(intermediate_meshes, input_dict)
            else:
                midpoint_chamfer_loss_val = _zero(device)

            if (
                brain_age_regressor is not None
                and loss_weights.get('brain_age', 0.0) > 0
                and epoch >= loss_weights.get('brain_age_start_epoch', 0)
            ):
                brain_age_loss_val = brain_age_trajectory_loss(
                    intermediate_meshes,
                    faces,
                    input_dict['age'],
                    brain_age_regressor,
                    loss_type=loss_weights.get('brain_age_loss_type', 'mse'),
                )
            else:
                brain_age_loss_val = _zero(device)

            if spectral_loss is not None and is_spectral_loss_active(loss_weights, epoch):
                spectral_loss_val_relative, spectral_loss_val_absolute = _trajectory_spectral_losses(
                    spectral_loss, intermediate_meshes, faces
                )
            else:
                spectral_loss_val_relative = _zero(device)
                spectral_loss_val_absolute = _zero(device)

            midpoint_chamfer_weight = (
                loss_weights.get('chamfer_midpoint', 0.0)
                if loss_weights.get('use_midpoint_chamfer', False)
                else 0.0
            )
            total_loss = (
                loss_weights['nc'] * nc_loss
                + loss_weights['lap_local'] * lap_loss_displacement
                + data_sim_weight(loss_weights) * data_sim_loss
                + loss_weights.get('ncc', 0.0) * ncc_loss
                + loss_weights.get('arap_local', 0.0) * arap_loss
                + loss_weights.get('ncc_deformed_target', 0.0) * ncc_deformed_target_loss
                + normal_matching_weight * normal_matching_loss
                + midpoint_chamfer_weight * midpoint_chamfer_loss_val
                + loss_weights.get('brain_age', 0.0) * brain_age_loss_val
                + loss_weights.get('spectral_loss_relative', 0.0) * spectral_loss_val_relative
                + loss_weights.get('spectral_loss_absolute', 0.0) * spectral_loss_val_absolute
            )

            running['nc_loss'] += nc_loss.item()
            running['data_sim_loss'] += data_sim_loss.item()
            running['data_sim_chamfer'] += _item(data_sim_chamfer)
            running['data_sim_mesh_swd'] += _item(data_sim_swd)
            running['data_sim_point_mesh_face'] += _item(data_sim_pmf)
            running['total_loss'] += total_loss.item()
            running['displacement_lap_loss'] += lap_loss_displacement.item()
            running['ncc_loss'] += ncc_loss.item()
            running['arap_loss'] += arap_loss.item()
            running['ncc_deformed_target_loss'] += ncc_deformed_target_loss.item()
            running['normal_matching_loss'] += normal_matching_loss.item()
            running['midpoint_chamfer_loss'] += midpoint_chamfer_loss_val.item()
            running['brain_age_loss'] += brain_age_loss_val.item()
            running['spectral_loss_relative'] += spectral_loss_val_relative.item()
            running['spectral_loss_absolute'] += spectral_loss_val_absolute.item()

            if i < 5:  # only save first 5 meshes
                _save_input_output_target(
                    epoch, i, input_dict, target_dict, outputs, faces, dirs, save_gifty
                )

    losses = {name: value / len(data_dict) for name, value in running.items()}
    losses['lap_loss_local'] = losses['displacement_lap_loss']
    return losses


########################################################################
# Final testing of a trained model
########################################################################

def test_IO_onlyNODE(net, data_dict, epoch, device, loss_variables, mesh_dir, validation=False, save_gifty=False, loss_weights=None):
    net.eval()
    running = defaultdict(float)
    dirs = _eval_mesh_dirs(mesh_dir, validation)
    input_mesh_dir, output_mesh_dir, target_mesh_dir = dirs

    with torch.no_grad():

        for i, (input_dict, target_dict, faces) in tqdm(enumerate(data_dict), desc=str(epoch)):

            outputs, displacement, intermediate_meshes = net(input_dict)  # outputs: (B, Nv, 3)

            nc_loss = mesh_normal_consistency_loss(outputs, faces, loss_variables['e2f'])

            v_lap = outputs - loss_variables['adj_matrix_val'].bmm(outputs) / loss_variables['adj_degree_val']
            lap_loss = (v_lap ** 2).sum(-1).mean()
            lap_loss_displacement = displacement_laplacian_loss(
                displacement, loss_variables['adj_matrix_val'], loss_variables['adj_degree_val']
            )

            chamfer_loss = chamfer_distance(outputs, target_dict['vertices'])[0]
            ncc_loss = NCC_loss(
                _mean_curvature(outputs, faces), _mean_curvature(input_dict['vertices'], faces)
            ).mean()

            if loss_weights.get('arap_local', 0.0) > 0 and outputs.shape[0] == 1:
                arap_loss = arap_energy_exact(input_dict['vertices'].squeeze(0), outputs.squeeze(0), get_neigh(faces.squeeze(0)).to(device))
            else:
                arap_loss = _zero(device)

            if input_dict.get('midpoint_vertices') is not None:
                midpoint_chamfer_loss_val = _midpoint_loss(intermediate_meshes, input_dict)
            else:
                midpoint_chamfer_loss_val = _zero(device)

            midpoint_chamfer_weight = (
                loss_weights.get('chamfer_midpoint', 0.0)
                if loss_weights.get('use_midpoint_chamfer', False)
                else 0.0
            )
            total_loss = (
                loss_weights['nc'] * nc_loss
                + loss_weights['lap_local'] * lap_loss_displacement
                + data_sim_weight(loss_weights) * chamfer_loss
                + loss_weights.get('ncc', 0.0) * ncc_loss
                + loss_weights.get('arap_local', 0.0) * arap_loss
                + midpoint_chamfer_weight * midpoint_chamfer_loss_val
            )

            running['nc_loss'] += nc_loss.item()
            running['lap_loss_local'] += lap_loss.item()
            running['chamfer_loss'] += chamfer_loss.item()
            running['total_loss'] += total_loss.item()
            running['ncc_loss'] += ncc_loss.item()
            running['arap_loss'] += arap_loss.item()
            running['displacement_lap_loss'] += lap_loss_displacement.item()
            running['midpoint_chamfer_loss'] += midpoint_chamfer_loss_val.item()

            if i < 5:  # only save first 5 meshes
                faces_np = faces[0].cpu().numpy()
                _save_input_output_target(
                    epoch, i, input_dict, target_dict, outputs, faces, dirs, save_gifty
                )

                # Intermediate meshes of the ODE trajectory, one folder per sample.
                mesh_folder = os.path.join(output_mesh_dir, f'mesh_{epoch}_{i}')
                os.makedirs(mesh_folder, exist_ok=True)
                for t_idx in range(intermediate_meshes.shape[0]):
                    intermediate_vertices = intermediate_meshes[t_idx, 0].cpu().numpy()
                    trimesh.Trimesh(intermediate_vertices, faces_np).export(
                        os.path.join(mesh_folder, f'intermediate_mesh_t{t_idx}.obj')
                    )
                    if save_gifty:
                        save_gifti_surface(
                            intermediate_vertices * 100, faces_np,
                            os.path.join(mesh_folder, f'intermediate_mesh_t{t_idx}.surf.gii'),
                        )

                # Ground-truth and predicted midpoint meshes (when the CSV provides one).
                if input_dict.get('midpoint_vertices') is not None:
                    midpoint_mesh_dir = os.path.join(mesh_dir, 'validation' if validation else 'test', 'midpoint_meshes')
                    os.makedirs(midpoint_mesh_dir, exist_ok=True)
                    midpoint_age = int(input_dict['midpoint_age'].reshape(-1)[0].item())
                    input_age_val = int(input_dict['age'].reshape(-1)[0].item())
                    midpoint_state_idx = midpoint_age - input_age_val
                    gt_midpoint_verts = input_dict['midpoint_vertices'][0].cpu().numpy()
                    trimesh.Trimesh(gt_midpoint_verts, faces_np).export(
                        os.path.join(midpoint_mesh_dir, f'midpoint_gt_age{midpoint_age}_{epoch}_{i}.obj')
                    )
                    if 0 <= midpoint_state_idx < intermediate_meshes.shape[0]:
                        pred_midpoint_verts = intermediate_meshes[midpoint_state_idx, 0].cpu().numpy()
                        pred_name = f'midpoint_pred_age{midpoint_age}_t{midpoint_state_idx}_{epoch}_{i}'
                        trimesh.Trimesh(pred_midpoint_verts, faces_np).export(
                            os.path.join(midpoint_mesh_dir, pred_name + '.obj')
                        )
                        if save_gifty:
                            save_gifti_surface(
                                pred_midpoint_verts * 100, faces_np,
                                os.path.join(midpoint_mesh_dir, pred_name + '.surf.gii'),
                            )
                            save_gifti_surface(
                                gt_midpoint_verts * 100, faces_np,
                                os.path.join(midpoint_mesh_dir, f'midpoint_gt_age{midpoint_age}_{epoch}_{i}.surf.gii'),
                            )

    losses = {name: value / len(data_dict) for name, value in running.items()}
    losses.setdefault('lap_loss_global', 0.0)
    print(
        'Test: nc_loss = {:.6f} | lap_loss = {:.6f} | chamfer_loss = {:.6f} | total_loss = {:.6f} | '
        'ncc_loss = {:.6f} | arap_loss = {:.6f} | displacement_lap_loss = {:.6f} | '
        'midpoint_chamfer_loss = {:.6f}'.format(
            losses['nc_loss'], losses['lap_loss_local'], losses['chamfer_loss'], losses['total_loss'],
            losses['ncc_loss'], losses['arap_loss'], losses['displacement_lap_loss'],
            losses['midpoint_chamfer_loss'],
        )
    )
    return losses
