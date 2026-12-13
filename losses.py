import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from scipy.sparse import load_npz


def get_neigh(face):
    return torch.cat((face[:, [0, 1]], face[:, [0, 2]], face[:, [1, 2]]), dim=0)


def arap_exact(vert_diff_t, vert_diff_0, neigh, n_vert, L):
    device = vert_diff_t.device
    S_neigh = torch.bmm(vert_diff_t.unsqueeze(2), vert_diff_0.unsqueeze(1))

    if L is not None:
        weight = -L[neigh[:, 0], neigh[:, 1]]
        S_neigh = weight[:, None, None] * S_neigh

    S = torch.zeros(n_vert, 3, 3, device=device)

    S = torch.index_add(S, 0, neigh[:, 0], S_neigh)
    S = torch.index_add(S, 0, neigh[:, 1], S_neigh)

    U, _, V = torch.svd(S.cpu(), compute_uv=True)

    U = U.to(device)
    V = V.to(device)

    R = torch.bmm(U, V.transpose(1, 2))

    Sigma = torch.ones(R.shape[0], 1, 3, device=device)
    Sigma[:, :, 2] = torch.det(R).unsqueeze(1)

    R = torch.bmm(U * Sigma, V.transpose(1, 2))

    return R


def arap_energy_exact(vert_t, vert_0, neigh, L=None, lambda_reg_len=1e-6):
    n_vert = vert_t.shape[0]

    vert_diff_t = vert_t[neigh[:, 0], :] - vert_t[neigh[:, 1], :]
    vert_diff_0 = vert_0[neigh[:, 0], :] - vert_0[neigh[:, 1], :]

    R_t = arap_exact(vert_diff_t, vert_diff_0, neigh, n_vert, L)

    R_neigh_t = 0.5 * (
        torch.index_select(R_t, 0, neigh[:, 0])
        + torch.index_select(R_t, 0, neigh[:, 1])
    )

    vert_diff_0_rot = torch.bmm(R_neigh_t, vert_diff_0.unsqueeze(2)).squeeze()
    acc_t_neigh = vert_diff_t - vert_diff_0_rot

    E_arap = acc_t_neigh.norm() ** 2 + lambda_reg_len * (vert_t - vert_0).norm() ** 2

    return E_arap


def similarity_exact(vert_diff_t, vert_diff_0, neigh, n_vert, L):
    """
    Computes the optimal Similarity Transformation (s * R) for each vertex.
    Mathematical basis:
    We want to minimize Sum || e_deformed - s * R * e_rest ||^2
    """
    device = vert_diff_t.device
    
    # 1. Compute Covariance Matrices S (Same as ARAP)
    # Outer product: deformed_edge * rest_edge^T
    S_neigh = torch.bmm(vert_diff_t.unsqueeze(2), vert_diff_0.unsqueeze(1))

    # Apply Laplacian weights (e.g., cotangent weights)
    if L is not None:
        weight = -L[neigh[:, 0], neigh[:, 1]]
        S_neigh = weight[:, None, None] * S_neigh
    else:
        # Default weights if L is not provided (uniform)
        weight = torch.ones(neigh.shape[0], device=device)

    # Accumulate S per vertex (Scatter-Gather)
    S = torch.zeros(n_vert, 3, 3, device=device)
    S = torch.index_add(S, 0, neigh[:, 0], S_neigh)
    S = torch.index_add(S, 0, neigh[:, 1], S_neigh)

    # 2. Compute Rotation R using SVD (Same as ARAP)
    # We move to CPU for SVD as batch SVD can be unstable/slow on GPU for some versions
    U, Sigma_diag, V = torch.svd(S.cpu(), compute_uv=True)

    U = U.to(device)
    V = V.to(device)
    Sigma_diag = Sigma_diag.to(device)

    # Basic Rotation R = U * V^T
    R = torch.bmm(U, V.transpose(1, 2))

    # Fix Reflections (Ensure det(R) == 1)
    Sigma_mat = torch.ones(R.shape[0], 1, 3, device=device)
    Sigma_mat[:, :, 2] = torch.det(R).unsqueeze(1)
    
    # Recompute R with sign fix
    R = torch.bmm(U * Sigma_mat, V.transpose(1, 2))

    # 3. Compute Scaling Factor 's' (NEW for Conformal)
    # The optimal scale s for minimizing ||q - sRp||^2 is:
    # s = Trace(R^T * S) / Sum(||p||^2)
    # Note: Trace(R^T * S) is exactly the sum of the singular values (Sigma_diag)
    # (after correcting for reflection)
    
    # Numerator: Sum of Singular values (trace of optimal rotated covariance)
    # We must apply the sign flip from reflection correction to the singular values
    corrected_sigmas = Sigma_diag.clone()
    # If determinant was negative, the smallest singular value contributes negatively
    det_signs = Sigma_mat[:, :, 2].squeeze() # 1 or -1
    corrected_sigmas[:, 2] *= det_signs
    
    numerator = corrected_sigmas.sum(dim=1) # shape (n_vert,)

    # Denominator: Sum of squared lengths of rest edges (weighted)
    # length_sq = ||p_i - p_j||^2
    rest_len_sq = (vert_diff_0 ** 2).sum(dim=1) # shape (n_edges,)
    
    if L is not None:
        weighted_rest_len_sq = weight * rest_len_sq
    else:
        weighted_rest_len_sq = rest_len_sq

    denominator = torch.zeros(n_vert, device=device)
    denominator.index_add_(0, neigh[:, 0], weighted_rest_len_sq)
    denominator.index_add_(0, neigh[:, 1], weighted_rest_len_sq)
    
    # Avoid division by zero
    denominator = torch.clamp(denominator, min=1e-6)
    
    # s is shape (n_vert, 1, 1) to broadcast with R
    s = (numerator / denominator).view(-1, 1, 1)
    
    # The optimal Similarity transform is s * R
    Sim = s * R

    return Sim


def conformal_energy_exact(vert_t, vert_0, neigh, L=None, lambda_reg_len=1e-6):
    """
    Calculates the Conformal Energy (As-Conformal-As-Possible).
    This measures deviation from local similarity transformations.
    """
    n_vert = vert_t.shape[0]

    # Compute edge vectors
    vert_diff_t = vert_t[neigh[:, 0], :] - vert_t[neigh[:, 1], :]
    vert_diff_0 = vert_0[neigh[:, 0], :] - vert_0[neigh[:, 1], :]

    # Get Optimal Similarity Transform per vertex (s*R)
    Sim_t = similarity_exact(vert_diff_t, vert_diff_0, neigh, n_vert, L)

    # Average the transformations at the two endpoints of each edge
    # This symmetrizes the energy so it's defined on edges
    Sim_neigh_t = 0.5 * (
        torch.index_select(Sim_t, 0, neigh[:, 0])
        + torch.index_select(Sim_t, 0, neigh[:, 1])
    )

    # Rotate and Scale the rest edge
    # target_edge = s * R * rest_edge
    vert_diff_0_sim = torch.bmm(Sim_neigh_t, vert_diff_0.unsqueeze(2)).squeeze()
    
    # Calculate deviation: || current_edge - target_edge ||
    acc_t_neigh = vert_diff_t - vert_diff_0_sim

    # Sum of squares
    E_conformal = acc_t_neigh.norm() ** 2 + lambda_reg_len * (vert_t - vert_0).norm() ** 2

    return E_conformal


def is_normal_matching_active(loss_weights, epoch):
    """
    Whether the normal matching loss should be computed and weighted at this epoch.

    Requires use_normal_matching=True. If use_normal_matching_schedule=False, the loss
    is active for all epochs once enabled. Otherwise it is active only for
    normal_matching_start_epoch <= epoch <= normal_matching_end_epoch (inclusive).
    Set normal_matching_end_epoch to -1 for no upper bound.
    """
    if not loss_weights.get('use_normal_matching', False):
        return False
    if not loss_weights.get('use_normal_matching_schedule', False):
        return True
    start = loss_weights.get('normal_matching_start_epoch', 0)
    end = loss_weights.get('normal_matching_end_epoch', -1)
    if epoch < start:
        return False
    if end >= 0 and epoch > end:
        return False
    return True


def parse_nc_weight_schedule(loss_weights):
    """Sorted ``(epoch, weight)`` milestones for the normal-consistency weight.

    Uses ``nc_weight_schedule_epochs`` and ``nc_weight_schedule_values``.
    Empty / missing lists mean a constant ``nc`` weight. Epochs are 1-indexed
    training epochs; an epoch of 0 applies from the start.
    """
    if loss_weights is None:
        return []
    epochs = loss_weights.get('nc_weight_schedule_epochs') or []
    values = loss_weights.get('nc_weight_schedule_values') or []
    if len(epochs) != len(values):
        raise ValueError(
            "nc_weight_schedule_epochs and nc_weight_schedule_values must have "
            f"the same length (got {len(epochs)} epochs and {len(values)} values)"
        )
    return sorted((int(epoch), float(weight)) for epoch, weight in zip(epochs, values))


def nc_weight_at_epoch(loss_weights, epoch):
    """Normal-consistency weight at a 1-indexed training epoch.

    Holds ``nc`` until the first milestone, then the latest milestone with
    ``milestone_epoch <= epoch``. Prefers ``nc_default`` so live updates to
    ``nc`` do not change the fallback.
    """
    if loss_weights is None:
        return 0.0
    default_w = float(loss_weights.get('nc_default', loss_weights.get('nc', 0.0)) or 0.0)
    weight = default_w
    for milestone_epoch, milestone_weight in parse_nc_weight_schedule(loss_weights):
        if epoch >= milestone_epoch:
            weight = milestone_weight
        else:
            break
    return weight


def parse_spectral_absolute_weight_schedule(loss_weights):
    """Sorted ``(epoch, weight)`` milestones from the config lists.

    Uses ``spectral_loss_weight_schedule_epochs`` and
    ``spectral_loss_weight_schedule_values``. Empty / missing lists mean no
    piecewise schedule. Epochs are 1-indexed training epochs.
    """
    if loss_weights is None:
        return []
    epochs = loss_weights.get('spectral_loss_weight_schedule_epochs') or []
    values = loss_weights.get('spectral_loss_weight_schedule_values') or []
    if len(epochs) != len(values):
        raise ValueError(
            "spectral_loss_weight_schedule_epochs and "
            "spectral_loss_weight_schedule_values must have the same length "
            f"(got {len(epochs)} epochs and {len(values)} values)"
        )
    return sorted((int(epoch), float(weight)) for epoch, weight in zip(epochs, values))


def spectral_absolute_weight_at_epoch(loss_weights, epoch):
    """Absolute SPANGY weight at a 1-indexed training epoch.

    Holds the configured default until the first scheduled epoch, then uses
    the latest milestone with ``milestone_epoch <= epoch``. Prefers
    ``spectral_loss_absolute_default`` so live updates to
    ``spectral_loss_absolute`` do not change the fallback.
    """
    if loss_weights is None:
        return 0.0
    default_w = float(
        loss_weights.get(
            'spectral_loss_absolute_default',
            loss_weights.get('spectral_loss_absolute', 0.0),
        ) or 0.0
    )
    weight = default_w
    for milestone_epoch, milestone_weight in parse_spectral_absolute_weight_schedule(loss_weights):
        if epoch >= milestone_epoch:
            weight = milestone_weight
        else:
            break
    return weight


def max_configured_spectral_absolute_weight(loss_weights):
    """Largest absolute weight that the config may apply (default or schedule)."""
    default_w = float((loss_weights or {}).get('spectral_loss_absolute', 0.0) or 0.0)
    milestones = parse_spectral_absolute_weight_schedule(loss_weights)
    if not milestones:
        return default_w
    return max(default_w, max(weight for _, weight in milestones))


def is_spectral_loss_active(loss_weights, epoch):
    """Whether relative and/or absolute SPANGY loss should be applied at this epoch.

    Active when ``spectral_loss_relative`` or the scheduled absolute weight is
    positive and ``spectral_loss_start_epoch`` <= epoch <= ``spectral_loss_end_epoch``
    (inclusive). Set ``spectral_loss_end_epoch`` to -1 for no upper bound.
    """
    if loss_weights is None:
        return False
    rel_w = loss_weights.get('spectral_loss_relative', 0.0)
    abs_w = spectral_absolute_weight_at_epoch(loss_weights, epoch)
    if rel_w <= 0 and abs_w <= 0:
        return False
    start = loss_weights.get('spectral_loss_start_epoch', 0)
    end = loss_weights.get('spectral_loss_end_epoch', -1)
    if epoch < start:
        return False
    if end >= 0 and epoch > end:
        return False
    return True


def make_spectral_absolute_weight_scheduler(loss_weights):
    """Torch ``LambdaLR`` for the piecewise absolute SPANGY weight.

    Milestones come from ``spectral_loss_weight_schedule_epochs`` /
    ``spectral_loss_weight_schedule_values``. Returns ``(optimizer, scheduler)``,
    or ``(None, None)`` when no schedule list is configured.

    Step the scheduler once per training epoch. The dummy optimizer's
    ``param_groups[0]['lr']`` is the current weight (base lr is 1.0).
    """
    milestones = parse_spectral_absolute_weight_schedule(loss_weights)
    if not milestones:
        return None, None

    default_w = float(loss_weights.get('spectral_loss_absolute', 0.0) or 0.0)
    loss_weights['spectral_loss_absolute_default'] = default_w

    dummy_param = nn.Parameter(torch.zeros(1))
    dummy_optimizer = torch.optim.SGD([dummy_param], lr=1.0)

    def _abs_weight_lambda(step):
        # LambdaLR last_epoch is 0-indexed; training epochs are 1-indexed.
        train_epoch = step + 1
        weight = default_w
        for milestone_epoch, milestone_weight in milestones:
            if train_epoch >= milestone_epoch:
                weight = milestone_weight
            else:
                break
        return weight

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        dummy_optimizer, lr_lambda=_abs_weight_lambda
    )
    # LambdaLR.reset sets optimizer._step_count to 0; mark a step so the first
    # real scheduler.step() does not warn about stepping before optimizer.step().
    dummy_optimizer.step()
    return dummy_optimizer, scheduler


def bidirectional_normal_matching_loss(
    deformed_verts,
    target_verts,
    faces,
    abs_cosine=False,
):
    """
    Bi-directional cosine loss between vertex normals on deformed and target surfaces.
    For each vertex, normals are compared to the normal at the nearest neighbour vertex
    on the other surface (deformed -> target and target -> deformed).

    Args:
        deformed_verts: (B, V, 3) final deformed mesh vertices after Euler integration.
        target_verts: (B, V, 3) target mesh vertices.
        faces: (B, F, 3) or (F, 3) triangle indices (same topology).
        abs_cosine: if True, use |cos(theta)| so opposite normals are treated as aligned.

    Returns:
        Scalar mean loss: 0.5 * (L_{deform->target} + L_{target->deform}).
    """
    from pytorch3d.ops.knn import knn_gather, knn_points
    from utils.utils import compute_vertex_normal_batched

    deformed_normals = compute_vertex_normal_batched(deformed_verts, faces)
    target_normals = compute_vertex_normal_batched(target_verts, faces)

    def _directional_loss(x, y, x_normals, y_normals):
        x_nn = knn_points(x, y, K=1)
        y_normals_near = knn_gather(y_normals, x_nn.idx)[..., 0, :]
        cosine_sim = torch.nn.functional.cosine_similarity(
            x_normals, y_normals_near, dim=2, eps=1e-6
        )
        if abs_cosine:
            cosine_sim = torch.abs(cosine_sim)
        return (1.0 - cosine_sim).mean()

    loss_deform_to_target = _directional_loss(
        deformed_verts, target_verts, deformed_normals, target_normals
    )
    loss_target_to_deform = _directional_loss(
        target_verts, deformed_verts, target_normals, deformed_normals
    )
    return 0.5 * (loss_deform_to_target + loss_target_to_deform)


def brain_age_trajectory_loss(
    intermediate_meshes,
    faces,
    input_age,
    age_regressor,
    loss_type: str = "mse",
):
    """Compare predicted brain age to simulated age at each ODE state.

    Each ODE state ``state_idx`` corresponds to biological age
    ``input_age + state_idx`` (same convention as ``template_curvature_ncc_loss``).

    Curvature is computed per intermediate mesh in a loop; all normalized
    features are then passed through the frozen regressor in one batched forward.

    Args:
        intermediate_meshes: (T, B, N, 3) trajectory from odeint.
        faces: (F, 3) or (B, F, 3) mesh connectivity.
        input_age: scalar biological age at the first ODE state.
        age_regressor: FrozenBrainAgeRegressor instance.
        loss_type: ``mse`` or ``l1``.

    Returns:
        Scalar loss averaged over all T*B trajectory states.
    """
    from utils.utils import calculate_mean_curvature

    device = intermediate_meshes.device
    if isinstance(input_age, torch.Tensor):
        if input_age.numel() == 1:
            input_age_val = float(input_age.reshape(-1)[0].item())
        else:
            input_age_val = float(input_age[0].item())
    else:
        input_age_val = float(input_age)

    n_states, batch_size = intermediate_meshes.shape[0], intermediate_meshes.shape[1]
    if faces.dim() == 2:
        batched_faces = faces.unsqueeze(0).expand(batch_size, -1, -1)
    else:
        batched_faces = faces

    x_list = []
    pos_list = []
    target_list = []
    for state_idx in range(n_states):
        mesh_verts = intermediate_meshes[state_idx]
        curv = calculate_mean_curvature(mesh_verts, batched_faces).squeeze(-1)
        x, pos = age_regressor.build_normalized_features_from_curvature(mesh_verts, curv)
        simulated_age = input_age_val + state_idx
        for b in range(batch_size):
            x_list.append(x[b])
            pos_list.append(pos[b])
            target_list.append(simulated_age)

    x_all = torch.stack(x_list, dim=0)
    pos_all = torch.stack(pos_list, dim=0)
    pred_all = age_regressor.predict_ages_from_features(x_all, pos_all)
    target_all = torch.tensor(target_list, device=device, dtype=pred_all.dtype)

    if loss_type == "l1":
        return torch.nn.functional.l1_loss(pred_all, target_all)
    return torch.nn.functional.mse_loss(pred_all, target_all)


def midpoint_chamfer_loss(
    intermediate_meshes,
    midpoint_vertices,
    midpoint_age,
    input_age,
):
    """Chamfer distance between the ODE mesh at midpoint age and the GT midpoint mesh.

    Each ODE state ``state_idx`` corresponds to biological age ``input_age + state_idx``
    (same convention as ``template_curvature_ncc_loss``).

    Args:
        intermediate_meshes: (T, B, N, 3) trajectory from odeint (includes final mesh).
        midpoint_vertices: (B, N, 3) ground-truth midpoint mesh vertices, or None.
        midpoint_age: scalar or (B,) biological age of the midpoint mesh.
        input_age: scalar biological age at the first ODE state.

    Returns:
        Scalar chamfer loss, or 0 if midpoint data is missing or age is out of range.
    """
    from utils.chamfer_loss import chamfer_distance

    device = intermediate_meshes.device
    if midpoint_vertices is None or midpoint_age is None:
        return torch.tensor(0.0, device=device)

    if isinstance(input_age, torch.Tensor):
        if input_age.numel() == 1:
            input_age = int(input_age.reshape(-1)[0].item())
        else:
            input_age = int(input_age[0].item())
    else:
        input_age = int(input_age)

    if isinstance(midpoint_age, torch.Tensor):
        if midpoint_age.numel() == 1:
            midpoint_age = int(midpoint_age.reshape(-1)[0].item())
        else:
            midpoint_age = int(midpoint_age[0].item())
    else:
        midpoint_age = int(midpoint_age)

    state_idx = midpoint_age - input_age
    if state_idx < 0 or state_idx >= intermediate_meshes.shape[0]:
        return torch.tensor(0.0, device=device)

    pred_verts = intermediate_meshes[state_idx]
    return chamfer_distance(pred_verts, midpoint_vertices)[0]


def NCC_loss(x, y):
    """
    Computes the Normalized Cross Correlation (NCC) loss between x and y with batch support.
    Args:
        x: Tensor of shape (B, ...)
        y: Tensor of shape (B, ...)
    Returns:
        loss_cc: Tensor of shape (B,) or scalar if reduced
    """
    # Flatten all but batch dimension
    B = x.shape[0]
    x_flat = x.view(B, -1)
    y_flat = y.view(B, -1)
    x_mean = x_flat.mean(dim=1, keepdim=True)
    y_mean = y_flat.mean(dim=1, keepdim=True)
    x_std = x_flat.std(dim=1, unbiased=False, keepdim=True)
    y_std = y_flat.std(dim=1, unbiased=False, keepdim=True)
    ncc = ((x_flat - x_mean) * (y_flat - y_mean)).mean(dim=1) / (x_std.squeeze(1) * y_std.squeeze(1) + 1e-8)
    loss_cc = 1 - ncc
    return loss_cc


def glass_skull_loss(intermediate_meshes: torch.Tensor, bounds=1.0) -> torch.Tensor:
    """Penalize vertices outside an axis-aligned box (glass-skull constraint).

    For each coordinate, ``relu(|x| - bound)`` is positive only when that vertex
    lies outside ``[-bound, bound]`` along that axis. Squaring yields a penalty
    that grows sharply with escape distance.

    Args:
        intermediate_meshes: Vertex positions from the ODE trajectory. Accepts
            ``[T, B, N, 3]`` (all intermediate states from ``odeint``),
            ``[B, N, 3]``, or ``[N, 3]``.
        bounds: Half-widths of the allowed box. Either a single scalar applied to
            all axes (cube), or a length-3 sequence/tensor ``[bx, by, bz]`` giving
            a separate half-width for the x, y, and z directions.

    Returns:
        Scalar mean squared out-of-bounds penalty over all states, batch items,
        vertices, and coordinates present in ``intermediate_meshes``.
    """
    if isinstance(bounds, (int, float)):
        bounds_t = torch.as_tensor(
            [bounds, bounds, bounds],
            dtype=intermediate_meshes.dtype,
            device=intermediate_meshes.device,
        )
    else:
        bounds_t = torch.as_tensor(
            bounds, dtype=intermediate_meshes.dtype, device=intermediate_meshes.device
        )
        if bounds_t.numel() != 3:
            raise ValueError(
                f"glass_skull_loss expects a scalar or length-3 bounds, got {tuple(bounds_t.shape)}"
            )
    # Broadcast per-axis bounds over the last (coordinate) dim.
    out_of_bounds = torch.relu(torch.abs(intermediate_meshes) - bounds_t)
    return torch.mean(out_of_bounds ** 2)


def kinetic_energy(intermediate_meshes: torch.Tensor) -> torch.Tensor:
    """Path-length (kinetic energy) penalty over the ODE trajectory.

    For each vertex, total path energy is the sum of L2 norms of displacements
    between consecutive integration states (input mesh at ``t=0`` through the
    final mesh). The returned scalar is the mean path energy over all vertices
    and batch items.

    Args:
        intermediate_meshes: Vertex positions from the ODE trajectory, shaped
            ``[T, B, N, 3]`` (all states from ``odeint``, where index 0 is the
            input mesh). ``[T, N, 3]`` is also accepted. At least 2 states
            (``T >= 2``) are required.

    Returns:
        Scalar mean path energy over vertices, batch items, and time steps.
    """
    if intermediate_meshes.shape[0] < 2:
        return torch.zeros((), dtype=intermediate_meshes.dtype, device=intermediate_meshes.device)

    displacement = intermediate_meshes[1:] - intermediate_meshes[:-1]
    step_lengths = torch.linalg.norm(displacement, dim=-1)
    path_energy = step_lengths.sum(dim=0)
    return path_energy.mean()


def white_matter_tether_loss(intermediate_meshes: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Radial-velocity penalty discouraging outward (expanding) displacement.

    Across the ODE trajectory, the per-step displacement between consecutive
    intermediate meshes is computed. The component of that displacement pointing
    radially outward from the origin is penalized, while inward motion (buckling
    toward the centre) is left free. This acts as a soft "white-matter tether"
    that resists expansion of the surface.

    For each consecutive pair ``(x_prev, x_next)``:
      * ``displacement = x_next - x_prev``
      * ``direction_outward = x_prev / (||x_prev|| + eps)``
      * ``v_radial = <displacement, direction_outward>`` (positive = expanding)
      * penalty ``= relu(v_radial) ** 2`` (only the outward component is penalized)

    Args:
        intermediate_meshes: Vertex positions from the ODE trajectory, shaped
            ``[T, B, N, 3]`` (all states from ``odeint``). ``[T, N, 3]`` is also
            accepted. At least 2 states (``T >= 2``) are required.
        eps: Small constant to avoid division by zero at the origin.

    Returns:
        Scalar mean squared outward displacement component over all consecutive
        step pairs, batch items, and vertices.
    """
    if intermediate_meshes.shape[0] < 2:
        return torch.zeros((), dtype=intermediate_meshes.dtype, device=intermediate_meshes.device)

    x_prev = intermediate_meshes[:-1]
    x_next = intermediate_meshes[1:]
    displacement = x_next - x_prev

    direction_outward = x_prev / (torch.norm(x_prev, dim=-1, keepdim=True) + eps)
    # Radial component of the step displacement (positive = outward/expanding).
    v_radial = torch.sum(displacement * direction_outward, dim=-1)
    # Only penalize outward motion; allow inward buckling (negative v_radial).
    expansion_penalty = torch.relu(v_radial)
    return torch.mean(expansion_penalty ** 2)


def compute_2D_deformation_gradient_F(moving_verts, deform_verts, moving_faces):
    """
    This function chooses a basic for each face such that the deformation gradient is invariant to rotation.
    This is done by choosing a basis that is aligned with the edge and the normal.
    moving_verts: (B, V, 3)
    deform_verts: (B, V, 3)
    moving_faces: (F, 3) - assumed to be the same for all items in batch
    Returns:
        J: (B, F) areal distortion per face
    """

    # def compute_face_normals(verts, faces):
    #     v0 = verts[:, faces[:, 0], :]
    #     v1 = verts[:, faces[:, 1], :]
    #     v2 = verts[:, faces[:, 2], :]
    #     normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
    #     return torch.nn.functional.normalize(normals, dim=-1)

    # def build_tangent_basis(normals):
    #     B, F, _ = normals.shape
    #     arbitrary = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float, device=normals.device).view(1, 1, 3).expand(B, F, 3)
    #     mask = (torch.abs(normals) > 0.99).all(dim=-1, keepdim=True)
    #     alternative = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float, device=normals.device).view(1, 1, 3).expand(B, F, 3)
    #     arbitrary = torch.where(mask, alternative, arbitrary)
    #     t1 = torch.nn.functional.normalize(torch.cross(normals, arbitrary, dim=-1), dim=-1)
    #     t2 = torch.nn.functional.normalize(torch.cross(normals, t1, dim=-1), dim=-1)
    #     return t1, t2

    def build_aligned_basis(edge1, normals):
            """
            Constructs a basis [t1, t2, n] where t1 is aligned with edge1.
            """
            # t1 is simply the normalized first edge
            t1 = torch.nn.functional.normalize(edge1, dim=-1)
            
            # t2 is perpendicular to both n and t1 (Cross product)
            # Since n and t1 are unit and orthogonal, t2 is unit.
            t2 = torch.cross(normals, t1, dim=-1)
            
            return t1, t2

    # # Properly index faces: moving_verts[:, moving_faces] gives (B, F, 3, 3)
    moving_triangles = moving_verts[:, moving_faces]  # (B, F, 3, 3)
    deform_triangles = deform_verts[:, moving_faces]  # (B, F, 3, 3)

    # 2. Compute Edges (B, F_count, 3)
    # Edge 1: v1 - v0
    moving_edge1 = moving_triangles[:, :, 1] - moving_triangles[:, :, 0]
    moving_edge2 = moving_triangles[:, :, 2] - moving_triangles[:, :, 0]
    
    deform_edge1 = deform_triangles[:, :, 1] - deform_triangles[:, :, 0]
    deform_edge2 = deform_triangles[:, :, 2] - deform_triangles[:, :, 0]

    # 3. Compute Normals (Standard Cross Product)
    moving_normals = torch.cross(moving_edge1, moving_edge2, dim=-1)
    moving_normals = torch.nn.functional.normalize(moving_normals, dim=-1)

    deform_normals = torch.cross(deform_edge1, deform_edge2, dim=-1)
    deform_normals = torch.nn.functional.normalize(deform_normals, dim=-1)


    # moving_normals = compute_face_normals(moving_verts, moving_faces).float()  # (B, F, 3)
    # deform_normals = compute_face_normals(deform_verts, moving_faces).float()


    moving_t1, moving_t2 = build_aligned_basis(moving_edge1, moving_normals)
    deform_t1, deform_t2 = build_aligned_basis(deform_edge1, deform_normals)

    moving_transformation_matrix = torch.stack([moving_t1, moving_t2, moving_normals], dim=-1)  # (B, F, 3, 3)
    deform_transformation_matrix = torch.stack([deform_t1, deform_t2, deform_normals], dim=-1)

    det_moving = torch.linalg.det(moving_transformation_matrix)  # (B, F)
    swap_mask = det_moving < 0  # (B, F)
    # Fix orientation by swapping columns [0, 1] where determinant is negative
    # Use proper boolean indexing that preserves batch and face dimensions
    swap_mask_expanded = swap_mask.unsqueeze(-1).unsqueeze(-1)  # (B, F, 1, 1) for broadcasting
    # Swap columns 0 and 1 where swap_mask is True
    col0 = moving_transformation_matrix[:, :, :, 0:1]  # (B, F, 3, 1)
    col1 = moving_transformation_matrix[:, :, :, 1:2]  # (B, F, 3, 1)
    col0_swapped = torch.where(swap_mask_expanded, col1, col0)
    col1_swapped = torch.where(swap_mask_expanded, col0, col1)
    moving_transformation_matrix = torch.cat([
        col0_swapped, col1_swapped, moving_transformation_matrix[:, :, :, 2:3]
    ], dim=-1)

    det_deform = torch.linalg.det(deform_transformation_matrix)  # (B, F)
    swap_mask = det_deform < 0  # (B, F)
    # Fix orientation by swapping columns [0, 1] where determinant is negative
    swap_mask_expanded = swap_mask.unsqueeze(-1).unsqueeze(-1)  # (B, F, 1, 1) for broadcasting
    col0 = deform_transformation_matrix[:, :, :, 0:1]  # (B, F, 3, 1)
    col1 = deform_transformation_matrix[:, :, :, 1:2]  # (B, F, 3, 1)
    col0_swapped = torch.where(swap_mask_expanded, col1, col0)
    col1_swapped = torch.where(swap_mask_expanded, col0, col1)
    deform_transformation_matrix = torch.cat([
        col0_swapped, col1_swapped, deform_transformation_matrix[:, :, :, 2:3]
    ], dim=-1)


    #projection to 2D
    moving_triangles_2D = torch.matmul(moving_triangles, moving_transformation_matrix)[..., :2]  # (B, F, 3, 2)
    deform_triangles_2D = torch.matmul(deform_triangles, deform_transformation_matrix)[..., :2]

    moving_edges = torch.stack([
        moving_triangles_2D[:, :, 1] - moving_triangles_2D[:, :, 0],
        moving_triangles_2D[:, :, 2] - moving_triangles_2D[:, :, 0]
    ], dim=-2)  # (B, F, 2, 2)

    deform_edges = torch.stack([
        deform_triangles_2D[:, :, 1] - deform_triangles_2D[:, :, 0],
        deform_triangles_2D[:, :, 2] - deform_triangles_2D[:, :, 0]
    ], dim=-2)  # (B, F, 2, 2)

    F_tensor = torch.linalg.solve(moving_edges, deform_edges).transpose(-1, -2)  # (B, F, 2, 2)
    return F_tensor

# def hyperelasticity_loss(faces, deform_verts, initial_verts):

#     # F_g = compute_2D_deformation_gradient_F(initial_verts, deform_verts, moving_faces)
#     F_e = compute_2D_deformation_gradient_F(initial_verts, deform_verts, faces)

#     # F_e = torch.matmul(F, torch.linalg.inv(F_g))

#     J = torch.det(F_e).unsqueeze(2)

#     trace_1 = torch.einsum('...ij,...ij->...', F_e, F_e.transpose(-1, -2)).unsqueeze(2)

#     miu = 1
#     W = 50 * miu * ((J - 1) ** 2) + (0.5 * miu * (trace_1 * (torch.clamp(J, min=1e-6) ** -1) - 2))
#     # Set energy to 0 where J < 0 (inverted elements)
#     W = torch.where(J < 0, torch.zeros_like(W), W)

#     # Compute loss: mean over faces, then mean over batch (or keep per-batch if needed)
#     # Current: averages over all batches and faces
#     hyperelasticity_loss = torch.sqrt(torch.mean(W**2))

#     return hyperelasticity_loss


def hyperelasticity_loss(faces, deform_verts, initial_verts, Fg=None, k_bulk=None, k_shear=None):
    """
    Computes a hyperelastic energy loss (approx. Symmetric Dirichlet / ARAP-like).

    Args:
        faces: (F, 3) LongTensor
        deform_verts: (B, V, 3)
        initial_verts: (B, V, 3)
        Fg: optional growth deformation gradient (B, F, 1, 2, 2)
        k_bulk: trainable bulk modulus scalar (nn.Parameter or float).
                Defaults to 50.0 when None.
        k_shear: trainable shear modulus scalar (nn.Parameter or float).
                 Defaults to 0.5 when None.
    """
    # 1. Compute F (B, F, 2, 2)
    F = compute_2D_deformation_gradient_F(initial_verts, deform_verts, faces)
    if Fg is not None:
        # print('Using Fg')
        # print(Fg.shape)
        # print(F.shape)
        Fg = Fg.squeeze(2)
        F = torch.matmul(F, torch.linalg.inv(Fg))

    # 2. Compute Reference Areas for Integration
    # We need the area of the triangles in the INITIAL configuration to weight the energy properly
    v0 = initial_verts[:, faces[:, 0]]
    v1 = initial_verts[:, faces[:, 1]]
    v2 = initial_verts[:, faces[:, 2]]
    # Area = 0.5 * |(v1-v0) x (v2-v0)|
    cross_prod = torch.cross(v1 - v0, v2 - v0, dim=-1)
    ref_areas = 0.5 * torch.linalg.norm(cross_prod, dim=-1) # (B, F)
    
    # 3. Compute Invariants
    # J (determinant) - Measures Area Change
    J = torch.linalg.det(F) # (B, F)
    
    # I1 (Trace of F.T @ F) - Measures Distortion
    # This is simply the sum of all elements squared: sum(F_ij^2)
    I1 = (F ** 2).sum(dim=(-1, -2)) # (B, F)

    # 4. Compute Energy Density W
    miu = 1.0
    if k_bulk is None:
        k_bulk = 50.0 * miu
    else:
        # clamp to avoid zero/negative moduli during gradient updates
        k_bulk = torch.clamp(k_bulk, min=1e-6)
    if k_shear is None:
        k_shear = 0.5 * miu
    else:
        k_shear = torch.clamp(k_shear, min=1e-6)

    # Compressibility Term: (J - 1)^2
    # If J < 0, this term becomes large (e.g. (-1 - 1)^2 = 4), naturally penalizing inversion.
    term_area = k_bulk * ((J - 1) ** 2)
    
    # Distortion Term: (I1 / J - 2)
    # We clamp J only for the division to avoid exploding gradients/NaNs at 0
    # Note: We clamp to a small positive value so inverted elements report high energy 
    # (since I1 is positive, if J is clamped to epsilon, I1/eps is huge).
    # J_clamped = torch.clamp(J, min=1e-6)
    # term_distort = k_shear * ((I1 / J_clamped) - 2)
    term_distort = k_shear * (I1 + (I1/(J**2 + 1e-8)) -4)
    
    W = term_area + term_distort # (B, F)

    # 5. Integrate over domain (Total Energy)
    # Energy = Sum(Density * Area)
    # We sum over faces, then average over batch
    total_energy_per_batch = (W * ref_areas).sum(dim=1)
    loss = total_energy_per_batch.mean()

    return loss, F


class Spangy():
    def __init__(self, mass_matrix_path, eigVal_path, eigVects_path, reference_band_power_path, absolute_band_power_path, device='cpu'):
        device = torch.device(device)
        self.mass_np = load_npz(mass_matrix_path).tocoo()
        self.mass_matrix = torch.sparse_coo_tensor(
        torch.stack((
            torch.from_numpy(self.mass_np.row.astype(np.int64)),
            torch.from_numpy(self.mass_np.col.astype(np.int64)),
        )),
        torch.from_numpy(self.mass_np.data).float(),
        torch.Size(self.mass_np.shape),
    ).coalesce().to(device)
        self.eigvals = torch.from_numpy(np.load(eigVal_path)).float().to(device)
        self.eigenvectors = torch.from_numpy(np.load(eigVects_path)).float().to(device)
        # npy is (5 octave bands (2,3,4,5,6 bands), 18 ages); store as (18, 5) so the batch axis
        # of calculate_loss is the number of intermediate meshes.
        self.reference_band_power = torch.from_numpy(np.load(reference_band_power_path)).float().T.to(device)
        assert self.reference_band_power.shape == (18, 5), (
            f"reference_band_power shape is {tuple(self.reference_band_power.shape)}, "
            f"but should be (18, 5)"
        )

        self.absolute_band_power = torch.from_numpy(np.load(absolute_band_power_path)).float().T.to(device)
        assert self.absolute_band_power.shape == (18, 5), (
            f"absolute_band_power shape is {tuple(self.absolute_band_power.shape)}, "
            f"but should be (18, 5)"
        )

    def get_spectrum(self, mean_curvature):
        """Decompose batched mean curvature onto the template Laplacian eigenbasis
        and return the grouped SPANGY power spectrum.

        Fourier coefficients are mass-weighted inner products of curvature with the
        template eigenvectors. Power is then summed into octave bands of the
        template eigenvalues. The projection is batched and differentiable with
        respect to ``mean_curvature``.

        Template quantities may be shared across the batch ``(V, V)``, ``(M,)``,
        ``(V, M)`` or fully batched ``(B, V, V)``, ``(B, M)``, ``(B, V, M)``.
        Outputs are always batched tensors.

        Parameters
        ----------
        mass_matrix : Tensor, shape (V, V) or (B, V, V)
            Template FEM mass matrix (lap_b). Sparse COO/CSR is supported for
            the shared ``(V, V)`` case.
        eigenvals : Tensor, shape (M,) or (B, M)
            Template Laplacian eigenvalues (eigVal).
        eigenvectors : Tensor, shape (V, M) or (B, V, M)
            Template Laplacian eigenvectors (eigVects).
        mean_curvature : Tensor, shape (B, V)
            Subject mean curvature on the template vertices.

        Returns
        -------
        grouped_spectrum : Tensor, shape (B, L)
            Power in each spectral band.
        coefficients : Tensor, shape (B, M)
            Fourier coefficients on the eigenbasis.
        nlevels : Tensor, shape (B,)
            Number of spectral bands, repeated per batch item.
        group_indices : Tensor, shape (B, L, 2)
            Inclusive start and end eigenvalue indices in each band.
        """
        if mean_curvature.ndim != 2:
            raise ValueError(
                "mean_curvature must have shape (B, V), "
                f"got {tuple(mean_curvature.shape)}"
            )
        if self.eigvals.ndim not in (1, 2):
            raise ValueError(
                "eigenvals must have shape (M,) or (B, M), "
                f"got {tuple(self.eigvals.shape)}"
            )
        if self.eigenvectors.ndim not in (2, 3):
            raise ValueError(
                "eigenvectors must have shape (V, M) or (B, V, M), "
                f"got {tuple(self.eigenvectors.shape)}"
            )
        if self.mass_matrix.ndim not in (2, 3):
            raise ValueError(
                "mass_matrix must have shape (V, V) or (B, V, V), "
                f"got {tuple(self.mass_matrix.shape)}"
            )

        batch_size, n_vertices = mean_curvature.shape
        n_modes = self.eigvals.shape[-1]
        device = mean_curvature.device
        dtype = mean_curvature.dtype

        if self.eigenvectors.shape[-2] != n_vertices:
            raise ValueError(
                f"mean_curvature has {n_vertices} vertices but eigenvectors "
                f"have {self.eigenvectors.shape[-2]}"
            )
        if self.eigenvectors.shape[-1] != n_modes:
            raise ValueError(
                f"eigenvals have {n_modes} modes but eigenvectors have "
                f"{self.eigenvectors.shape[-1]}"
            )
        if self.mass_matrix.shape[-1] != n_vertices or self.mass_matrix.shape[-2] != n_vertices:
            raise ValueError(
                f"mass_matrix must be (V, V) or (B, V, V) with V={n_vertices}, "
                f"got {tuple(self.mass_matrix.shape)}"
            )

        for name, tensor, batched_ndim in (
            ("mass_matrix", self.mass_matrix, 3),
            ("eigenvals", self.eigvals, 2),
            ("eigenvectors", self.eigenvectors, 3),
        ):
            if tensor.ndim == batched_ndim and tensor.shape[0] != batch_size:
                raise ValueError(
                    f"{name} batch size {tensor.shape[0]} does not match "
                    f"mean_curvature batch size {batch_size}"
                )

        weighted_basis = self._mass_weighted_basis()
        if weighted_basis.ndim == 2:
            coefficients = mean_curvature @ weighted_basis.to(dtype=dtype)
        else:
            coefficients = torch.einsum(
                "bv,bvm->bm", mean_curvature, weighted_basis.to(dtype=dtype)
            )

        nlevels, group_indices = self._octave_band_indices(batch_size, device)
        # print(f"nlevels: {nlevels}, group_indices: {group_indices}")

        mode_idx = torch.arange(n_modes, device=device)
        starts = group_indices[..., 0]
        inclusive_ends = group_indices[..., 1].clone()
        inclusive_ends[..., -1] = inclusive_ends[..., -1] - 1
        band_mask = (
            (mode_idx >= starts.unsqueeze(-1)) & (mode_idx <= inclusive_ends.unsqueeze(-1))
        ).to(dtype=dtype)
        grouped_spectrum = torch.einsum("bm,blm->bl", coefficients ** 2, band_mask)

        nlevels_t = torch.full(
            (batch_size,), nlevels, dtype=torch.long, device=device
        )

        #compute relative band power
        relative_band_power = grouped_spectrum / torch.sum(grouped_spectrum[:,1:], dim=-1, keepdim=True)
        
        return grouped_spectrum, coefficients, nlevels_t, group_indices, relative_band_power


    def _mass_weighted_basis(self):
        """Compute M^T Φ for shared or batched dense/sparse mass matrices."""
        if self.mass_matrix.layout != torch.strided:
            if self.mass_matrix.ndim != 2:
                raise ValueError(
                    "sparse mass_matrix is only supported with shape (V, V)"
                )
            mass_t = self.mass_matrix.transpose(0, 1)
            if self.eigenvectors.ndim == 2:
                return torch.sparse.mm(mass_t, self.eigenvectors)
            batch_size, n_vertices, n_modes = self.eigenvectors.shape
            weighted = torch.sparse.mm(
                mass_t,
                self.eigenvectors.transpose(0, 1).reshape(n_vertices, batch_size * n_modes),
            )
            return weighted.reshape(n_vertices, batch_size, n_modes).transpose(0, 1)
        return self.mass_matrix.transpose(-2, -1) @ self.eigenvectors


    def _octave_band_indices(self, batch_size, device):
        """SPANGY octave-band start/end indices, expanded to (B, L, 2)."""
        batched_eigs = self.eigvals.ndim == 2
        eig_val = self.eigvals if batched_eigs else self.eigvals.unsqueeze(0)
        n_modes = eig_val.shape[-1]
        two = eig_val.new_tensor(2.0)
        nlevels_b = torch.floor(
            0.5 * torch.log(eig_val[:, -1] / eig_val[:, 1]) / torch.log(two)
        ).to(torch.long) + 2
        nlevels = int(nlevels_b[0].item())
        if torch.any(nlevels_b != nlevels):
            raise ValueError(
                "all batch items must share the same number of spectral bands"
            )

        group_indices = torch.zeros(
            eig_val.shape[0], nlevels, 2, dtype=torch.long, device=eig_val.device
        )
        lam1 = eig_val[:, 1]
        for k in range(nlevels - 2):
            lower = eig_val >= (lam1 * (2 ** (2 * k))).unsqueeze(-1)
            upper = eig_val <= (lam1 * (2 ** (2 * (k + 1)))).unsqueeze(-1)
            group_indices[:, k + 1, 0] = lower.to(torch.long).argmax(dim=-1)
            group_indices[:, k + 1, 1] = (
                n_modes - 1 - upper.flip(-1).to(torch.long).argmax(dim=-1)
            )

        group_indices[:, -1, 0] = group_indices[:, -2, 1] + 1
        group_indices[:, -1, 1] = n_modes - 1

        if not batched_eigs:
            group_indices = group_indices.expand(batch_size, -1, -1).contiguous()
        return nlevels, group_indices.to(device=device)

    def _z_score_filter(self, mean_curvature):
        """Winsorize per-mesh outliers beyond ±3σ without cloning or in-place writes.

        Values with z > 3 are replaced by the max in-range positive value on that
        mesh; values with z < -3 are replaced by the min in-range negative value.
        Built from ``torch.where`` / masked reductions so the result stays in the
        autograd graph of ``mean_curvature``.
        """
        curv_mean = mean_curvature.mean(dim=-1, keepdim=True)
        curv_std = mean_curvature.std(dim=-1, keepdim=True).clamp_min(1e-8)
        z = (mean_curvature - curv_mean) / curv_std

        high_mask = z > 3.0
        low_mask = z < -3.0
        within_high = (z <= 3.0) & (z > 0)
        within_low = (z >= -3.0) & (z < 0)

        max_in_range = mean_curvature.masked_fill(~within_high, float('-inf')).amax(dim=-1, keepdim=True)
        min_in_range = mean_curvature.masked_fill(~within_low, float('inf')).amin(dim=-1, keepdim=True)
        high_replace = torch.where(max_in_range.isfinite(), max_in_range, mean_curvature)
        low_replace = torch.where(min_in_range.isfinite(), min_in_range, mean_curvature)
        return torch.where(high_mask, high_replace, torch.where(low_mask, low_replace, mean_curvature))


    def calculate_loss(self, mean_curvature, return_powers=False):
        mean_curvature = self._z_score_filter(mean_curvature)
        grouped_spectrum, coefficients, nlevels, group_indices, relative_band_power = self.get_spectrum(mean_curvature)
        # assert grouped_spectrum.shape == (mean_curvature.shape[0], 7), f"grouped_spectrum shape is {tuple(grouped_spectrum.shape)}, but should be {(mean_curvature.shape[0], 7)}"
   

        # n_bands = int(nlevels.reshape(-1)[0].item())
        # assert n_bands == 7, f"nlevels is {n_bands}, but should be 7"

        # 7 SPANGY groups = DC + 5 octave bands + leftover. Template stores the
        # 5 octave bands; compare the last 3 over the last 18 trajectory states
        # (drops the input mesh when T=19).
        # pred_octave = relative_band_power[:, 1:]
        # pred_octave = pred_octave / pred_octave.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        num_meshes = relative_band_power.shape[0] -1
        # relative_band_power_loss = F.mse_loss(relative_band_power[-18:, 4:7], self.reference_band_power[-18:, 2:5]) # because ref and absolute band power atarts from B2 and ends at B6
        # absolute_band_power_loss = F.mse_loss(grouped_spectrum[-18:, 4:7], self.absolute_band_power[-18:, 2:5])

        # relative_band_power_loss = F.mse_loss(relative_band_power[1:, 4:7], self.reference_band_power[0:num_meshes, 2:5]) # because ref and absolute band power atarts from B2 and ends at B6
        # absolute_band_power_loss = F.mse_loss(grouped_spectrum[1:, 4:7], self.absolute_band_power[0:num_meshes, 2:5])

        relative_band_power_loss = F.mse_loss(relative_band_power[1:, 3:7], self.reference_band_power[0:num_meshes, 1:5]) # because ref and absolute band power atarts from B2 and ends at B6
        absolute_band_power_loss = F.mse_loss(grouped_spectrum[1:, 3:7], self.absolute_band_power[0:num_meshes, 1:5])

        if return_powers:
            return relative_band_power_loss, relative_band_power, absolute_band_power_loss, grouped_spectrum
        else:
            return relative_band_power_loss, absolute_band_power_loss


def mesh_swd_loss(verts1, faces1, verts2, faces2, n_proj=100, p=2, mode="varifold", n_samples=None, reduction="mean"):
    """Sliced Wasserstein loss between two triangle meshes (DDOT, Le et al., ICLR 2024).

    verts: (V, 3) or (B, V, 3); faces: (F, 3) or (B, F, 3). Unbatched or batch-size-1 inputs are broadcast
    against the other mesh's batch (e.g. B predictions vs. one target). Meshes within a batch must share
    the same vertex/face counts; the two sides may differ.
    mode="varifold": each mesh is the discrete measure sum_i a_i * delta(barycenter_i, normal_i) in R^6,
                     with a_i the face areas normalized to sum to 1 (Eq. 4).
    mode="sample":   each mesh is the empirical measure of n_samples points drawn uniformly on its surface.
    Returns the Monte Carlo estimate of SW_p^p with n_proj random directions (Eq. 6), averaged over the
    batch (reduction="mean") or per batch element (reduction="none", shape (B,)).
    """
    batched = verts1.dim() == 3 or verts2.dim() == 3
    B = max(verts1.shape[0] if verts1.dim() == 3 else 1, verts2.shape[0] if verts2.dim() == 3 else 1)
    bi = torch.arange(B, device=verts1.device)[:, None]
    supports, weights = [], []
    for v, f in ((verts1, faces1), (verts2, faces2)):
        v, f = v.expand(B, *v.shape[-2:]), f.expand(B, *f.shape[-2:])
        tri = v[bi[..., None], f]                                       # (B, F, 3, 3)
        cross = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1)
        dbl_area = cross.norm(dim=-1).clamp_min(1e-12)                  # (B, F)
        if mode == "varifold":
            supports.append(torch.cat([tri.mean(2), cross / dbl_area[..., None]], dim=-1))
            weights.append(dbl_area / dbl_area.sum(1, keepdim=True))
        else:
            m = n_samples or f.shape[1]
            idx = torch.multinomial(dbl_area.detach(), m, replacement=True)
            u, w = torch.rand(2, B, m, 1, device=v.device, dtype=v.dtype)
            su = u.sqrt()
            t = tri[bi, idx]                                            # (B, m, 3, 3)
            supports.append((1 - su) * t[:, :, 0] + su * (1 - w) * t[:, :, 1] + su * w * t[:, :, 2])
            weights.append(torch.full((B, m), 1.0 / m, device=v.device, dtype=v.dtype))

    theta = torch.randn(n_proj, supports[0].shape[-1], device=verts1.device, dtype=verts1.dtype)
    theta = theta / theta.norm(dim=1, keepdim=True)                     # uniform on S^{d-1}

    # 1D Wasserstein between weighted measures via their quantile functions:
    # W_p^p = int_0^1 |F^-1(z) - G^-1(z)|^p dz, evaluated exactly on the merged CDF breakpoints.
    x_proj, x_order = (supports[0] @ theta.T).transpose(1, 2).sort(dim=-1)   # (B, L, n)
    y_proj, y_order = (supports[1] @ theta.T).transpose(1, 2).sort(dim=-1)   # (B, L, m)
    x_cdf = weights[0][:, None].expand(-1, n_proj, -1).gather(2, x_order).cumsum(-1)
    y_cdf = weights[1][:, None].expand(-1, n_proj, -1).gather(2, y_order).cumsum(-1)
    qs = torch.cat([x_cdf, y_cdf], dim=-1).sort(dim=-1).values               # (B, L, n + m)
    dz = torch.diff(qs, dim=-1, prepend=torch.zeros_like(qs[..., :1]))
    xi = torch.searchsorted(x_cdf.detach().contiguous(), qs.detach().contiguous()).clamp_max(x_proj.shape[-1] - 1)
    yi = torch.searchsorted(y_cdf.detach().contiguous(), qs.detach().contiguous()).clamp_max(y_proj.shape[-1] - 1)
    w_pp = (dz * (x_proj.gather(2, xi) - y_proj.gather(2, yi)).abs().pow(p)).sum(-1).mean(-1)   # (B,)
    if reduction == "none":
        return w_pp if batched else w_pp[0]
    return w_pp.mean()