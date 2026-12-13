import torch
import torch.nn as nn

from models.models_IO.growth_corrector import TimeFiLM


class GrowthCorrectorAnisotropic(nn.Module):
    """
    Per-vertex MLP that predicts anisotropic growth correction parameters (a, b).

    Inputs per vertex: scalar time t and position (x, y, z) — same layout as ``GrowthCorrector``.

    Output: per-vertex (a, b) used to build a symmetric trace-zero 2x2 matrix
        M = [[ a,  b],
             [ b, -a]]
    The face-level correction is ``exp(M) @ Fg`` (see ``apply_growth_correction_anisotropic``).

    Raw MLP outputs are passed through ``tanh`` and scaled by ``max_anisotrophy`` so
    each of a and b lies in ``(-max_anisotrophy, max_anisotrophy)``.

    Time conditioning matches ``GrowthCorrector`` (concat or FiLM).
    """

    def __init__(
        self,
        num_hidden: int = 128,
        num_layers: int = 4,
        use_time_conditioning: bool = True,
        use_time_film: bool = False,
        time_film_hidden_dim: int = 128,
        max_anisotrophy: float = 1.0,
    ):
        super().__init__()
        self.max_anisotrophy = max_anisotrophy
        self.use_time_conditioning = use_time_conditioning
        self.use_time_film = use_time_film and use_time_conditioning

        time_concat_dim = 1 if (use_time_conditioning and not self.use_time_film) else 0
        in_dim = time_concat_dim + 3

        layers = []
        dim = in_dim
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(dim, num_hidden), nn.GELU()])
            dim = num_hidden
        layers.append(nn.Linear(dim, 2))
        self.net = nn.Sequential(*layers)
        last_linear = self.net[-1]
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)

        self.num_film_layers = num_layers - 1
        self.time_film = (
            TimeFiLM(
                num_layers_to_modulate=self.num_film_layers,
                layer_width=num_hidden,
                hidden_dim=time_film_hidden_dim,
            )
            if use_time_film and self.num_film_layers > 0
            else None
        )

    def _bound_ab(self, raw: torch.Tensor) -> torch.Tensor:
        """Map unconstrained MLP output to bounded (a, b) in (-max, max)."""
        return torch.tanh(raw) * self.max_anisotrophy

    def forward(self, positions: torch.Tensor, t) -> torch.Tensor:
        """
        Args:
            positions: (B, N, 3)
            t: scalar ODE time in [0, 1]

        Returns:
            ab: (B, N, 2) per-vertex parameters [a, b]
        """
        B, N, _ = positions.shape

        if self.use_time_conditioning:
            if not torch.is_tensor(t):
                t = torch.tensor(t, dtype=positions.dtype, device=positions.device)
            else:
                t = t.to(device=positions.device, dtype=positions.dtype)

        parts = []
        if self.use_time_conditioning and not self.use_time_film:
            parts.append(t.reshape(1, 1, 1).expand(B, N, 1))
        parts.append(positions)
        inp = torch.cat(parts, dim=-1)

        if self.time_film is not None:
            gamma, beta = self.time_film(t)
            film_idx = 0
            h = inp
            for layer in self.net:
                h = layer(h)
                if isinstance(layer, nn.GELU):
                    g = gamma[film_idx].view(1, 1, -1).to(dtype=h.dtype, device=h.device)
                    b = beta[film_idx].view(1, 1, -1).to(dtype=h.dtype, device=h.device)
                    h = g * h + b
                    film_idx += 1
            return self._bound_ab(h)
        return self._bound_ab(self.net(inp))


def symmetric_trace_zero_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Build symmetric trace-zero 2x2 matrices from scalar parameters a, b.

    Args:
        a, b: (...,) broadcastable to the same leading shape

    Returns:
        M: (..., 2, 2) with M = [[a, b], [b, -a]]
    """
    row0 = torch.stack([a, b], dim=-1)
    row1 = torch.stack([b, -a], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def vertex_to_face_ab(vertex_ab: torch.Tensor, faces: torch.Tensor):
    """
    Average per-vertex (a, b) onto faces.

    Args:
        vertex_ab: (B, N, 2)
        faces: (F, 3)

    Returns:
        face_a: (B, F)
        face_b: (B, F)
    """
    v0 = vertex_ab[:, faces[:, 0], :]
    v1 = vertex_ab[:, faces[:, 1], :]
    v2 = vertex_ab[:, faces[:, 2], :]
    face_ab = (v0 + v1 + v2) / 3.0
    return face_ab[..., 0], face_ab[..., 1]


def apply_growth_correction_anisotropic(
    Fg: torch.Tensor,
    face_a: torch.Tensor,
    face_b: torch.Tensor,
) -> torch.Tensor:
    """
    Apply anisotropic growth correction via matrix exponential.

    For each face, builds M = [[a, b], [b, -a]], G = exp(M), and returns G @ Fg.

    Args:
        Fg: (B, F, 1, 2, 2) or (B, F, 2, 2)
        face_a, face_b: (B, F)

    Returns:
        Fg_corrected with same shape as Fg
    """
    if Fg.dim() == 5:
        squeeze_middle = True
        Fg_work = Fg.squeeze(2)
    else:
        squeeze_middle = False
        Fg_work = Fg

    M = symmetric_trace_zero_matrix(face_a, face_b)
    growth_correction_matrix = torch.linalg.matrix_exp(M)
    Fg_corrected = growth_correction_matrix @ Fg_work

    if squeeze_middle:
        Fg_corrected = Fg_corrected.unsqueeze(2)
    return Fg_corrected


def growth_corrector_l2_loss(vertex_ab: torch.Tensor) -> torch.Tensor:
    """L2 penalty on per-vertex (a, b) magnitudes."""
    return (vertex_ab ** 2).mean()


def growth_corrector_laplacian_loss(
    vertex_ab: torch.Tensor,
    adj_matrix: torch.Tensor,
    adj_degree: torch.Tensor,
) -> torch.Tensor:
    """Uniform graph Laplacian energy on per-vertex (a, b) parameters."""
    if vertex_ab.dim() == 2:
        field = vertex_ab.unsqueeze(-1)
    else:
        field = vertex_ab
    v_lap = field - adj_matrix.bmm(field) / adj_degree
    return (v_lap ** 2).sum(-1).mean()
