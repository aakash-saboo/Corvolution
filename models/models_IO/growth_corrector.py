import torch
import torch.nn as nn


class TimeFiLM(nn.Module):
    """3-layer GELU MLP mapping scalar time -> FiLM (gamma, beta) per layer."""

    def __init__(self, num_layers_to_modulate: int, layer_width: int, hidden_dim: int = 128):
        super().__init__()
        self.num_layers_to_modulate = num_layers_to_modulate
        self.layer_width = layer_width
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * num_layers_to_modulate * layer_width),
        )
        # Start from identity FiLM (gamma=1, beta=0).
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, t: torch.Tensor):
        gb = self.net(t.reshape(1, 1)).reshape(self.num_layers_to_modulate, 2, self.layer_width)
        gamma = 1.0 + gb[:, 0, :]
        beta = gb[:, 1, :]
        return gamma, beta


class GrowthCorrector(nn.Module):
    """
    Per-vertex MLP that predicts a scalar correction to prescribed face growth.

    Inputs per vertex: scalar time t and position (x, y, z).
    Output: scalar added uniformly to both diagonal entries of the 2x2 growth tensor.

    Time conditioning:
      * ``use_time_conditioning == False``: time t is NOT used at all. The MLP
        input is just ``[x, y, z]`` and ``use_time_film`` is ignored.
      * ``use_time_conditioning == True`` (default): time t is fed to the MLP,
        and the placement is selected by ``use_time_film``:
          - ``use_time_film == False``: time t is concatenated to the input
            alongside the coordinates.
          - ``use_time_film == True``: time t is NOT concatenated; instead a
            trainable 3-layer GELU MLP maps t -> (gamma, beta) and each hidden
            layer activation is modulated as ``gamma * h + beta``.
    """

    def __init__(
        self,
        num_hidden: int = 128,
        num_layers: int = 4,
        use_time_conditioning: bool = True,
        use_time_film: bool = False,
        time_film_hidden_dim: int = 128,
    ):
        super().__init__()
        self.use_time_conditioning = use_time_conditioning
        # FiLM is only meaningful when time conditioning is enabled.
        self.use_time_film = use_time_film and use_time_conditioning

        # Time is concatenated only when conditioning is on and not using FiLM.
        time_concat_dim = 1 if (use_time_conditioning and not self.use_time_film) else 0
        in_dim = time_concat_dim + 3

        layers = []
        dim = in_dim
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(dim, num_hidden), nn.GELU()])
            dim = num_hidden
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)
        # Zero last layer so initial correction is 0 (prescribed growth unchanged at start).
        last_linear = self.net[-1]
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)

        # One FiLM (gamma, beta) per hidden GELU activation (never the last layer).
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

    def forward(self, positions: torch.Tensor, t) -> torch.Tensor:
        """
        Args:
            positions: (B, N, 3)
            t: scalar ODE time in [0, 1]

        Returns:
            correction: (B, N, 1) per-vertex scalar growth correction
        """
        B, N, _ = positions.shape

        # Only materialise t when it is actually used (concat or FiLM).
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
            return h
        return self.net(inp)


def vertex_to_face_correction(vertex_correction: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    Average per-vertex corrections onto faces.

    Args:
        vertex_correction: (B, N) or (B, N, 1)
        faces: (F, 3)

    Returns:
        face_correction: (B, F)
    """
    if vertex_correction.dim() == 3:
        vertex_correction = vertex_correction.squeeze(-1)
    v0 = vertex_correction[:, faces[:, 0]]
    v1 = vertex_correction[:, faces[:, 1]]
    v2 = vertex_correction[:, faces[:, 2]]
    return (v0 + v1 + v2) / 3.0


def apply_growth_correction(Fg: torch.Tensor, face_correction: torch.Tensor) -> torch.Tensor:
    """
    Add a scalar diagonal correction to prescribed growth Fg.

    Args:
        Fg: (B, F, 1, 2, 2) or (B, F, 2, 2)
        face_correction: (B, F)

    Returns:
        Fg_corrected with same shape as Fg
    """
    if Fg.dim() == 5:
        squeeze_middle = True
        Fg_work = Fg.squeeze(2)
    else:
        squeeze_middle = False
        Fg_work = Fg

    B, F, _, _ = Fg_work.shape
    diag = face_correction.reshape(B, F, 1, 1)
    eye = torch.eye(2, device=Fg.device, dtype=Fg.dtype)
    Fg_corrected = Fg_work + diag * eye

    if squeeze_middle:
        Fg_corrected = Fg_corrected.unsqueeze(2)
    return Fg_corrected


def growth_corrector_l2_loss(vertex_correction: torch.Tensor) -> torch.Tensor:
    """L2 penalty on per-vertex correction magnitudes."""
    if vertex_correction.dim() == 3:
        vertex_correction = vertex_correction.squeeze(-1)
    return (vertex_correction ** 2).mean()


def growth_corrector_laplacian_loss(
    vertex_correction: torch.Tensor,
    adj_matrix: torch.Tensor,
    adj_degree: torch.Tensor,
) -> torch.Tensor:
    """Uniform graph Laplacian energy on per-vertex scalar correction (B, N) or (B, N, 1)."""
    if vertex_correction.dim() == 2:
        field = vertex_correction.unsqueeze(-1)
    elif vertex_correction.shape[-1] == 1:
        field = vertex_correction
    else:
        field = vertex_correction.unsqueeze(-1)
    v_lap = field - adj_matrix.bmm(field) / adj_degree
    return (v_lap ** 2).sum(-1).mean()
