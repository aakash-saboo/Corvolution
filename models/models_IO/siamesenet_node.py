import torch
import torch.nn as nn

import numpy as np
from torchdiffeq import odeint_adjoint as odeint


class TimeFiLM(nn.Module):
    """3-layer GELU MLP mapping scalar time -> FiLM (gamma, beta)."""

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


def positional_encoding(coords: torch.Tensor, frequencies) -> torch.Tensor:
    """Sinusoidal (Fourier-feature) positional encoding for 3D coordinates.

    For every frequency ``f`` in ``frequencies`` and every axis (x, y, z), this
    appends ``[sin(f * coord), cos(f * coord)]`` to the encoding. The result is
    a Fourier-feature lift of ``coords`` into a higher-dim space, intended to
    help small MLPs express high-frequency variations in the velocity field.

    Args:
        coords: tensor of shape ``[..., 3]`` with raw ``(x, y, z)`` values.
        frequencies: 1-D iterable / tensor of angular frequencies. Each entry
            ``f`` is used directly — ``sin(f * coord)`` and ``cos(f * coord)``
            — with no implicit ``pi`` factor. Use e.g. ``[pi, 2*pi, 4*pi, ...]``
            for the NeRF schedule, or any user-defined set of frequencies.

    Returns:
        Tensor of shape ``[..., 6 * len(frequencies)]``. Channels are ordered
        per frequency as
        ``[sin(f*x), cos(f*x), sin(f*y), cos(f*y), sin(f*z), cos(f*z)]``.
    """
    if coords.shape[-1] != 3:
        raise ValueError(
            f"positional_encoding expects coords with last dim 3, got {tuple(coords.shape)}"
        )

    if not torch.is_tensor(frequencies):
        freqs = torch.as_tensor(list(frequencies), dtype=coords.dtype, device=coords.device)
    else:
        freqs = frequencies.to(dtype=coords.dtype, device=coords.device)
    if freqs.ndim != 1 or freqs.numel() == 0:
        raise ValueError(
            f"`frequencies` must be a non-empty 1-D sequence, got shape {tuple(freqs.shape)}"
        )

    # coords: [..., 3] -> [..., 1, 3]; freqs: [F] -> [F, 1] -> broadcast to [..., F, 3]
    scaled = coords.unsqueeze(-2) * freqs.view(-1, 1)
    sin_part = torch.sin(scaled)
    cos_part = torch.cos(scaled)
    # Interleave sin/cos along a new last axis: [..., F, 3, 2]
    encoded = torch.stack((sin_part, cos_part), dim=-1)
    return encoded.flatten(start_dim=-3)  # [..., 6F]


def integrate_trajectory(odefunc, vertices, step_size, tol=1e-5):
    """Euler-integrate ``dx/dt = odefunc(t, x)`` for ``t`` in [0, 1].

    Args:
        odefunc: ODE right-hand side ``f(t, x)`` operating on ``[B, N, 3]`` vertices.
        vertices: ``[B, N, 3]`` input-mesh coordinates (the ODE state at ``t = 0``).
        step_size: Euler step in normalised time (``1 / n_steps``; one step per year of age).
        tol: ``rtol`` / ``atol`` forwarded to ``torchdiffeq`` (unused by the fixed-step solver).

    Returns:
        ``[T, B, N, 3]`` trajectory with ``T = 1 + int(1 / step_size)`` states
        (the first is the input mesh, the last is the predicted target mesh).
    """
    forward_time = torch.tensor(
        np.linspace(0, 1, 1 + int(1 / step_size))
    ).float().type_as(vertices)
    return odeint(
        odefunc,
        vertices,
        forward_time,
        rtol=tol,
        atol=tol,
        method='euler',
        options={'step_size': step_size},
    )


class ODEFunc(nn.Module):
    """
    ODE right-hand side on the vertex coordinates (state is just ``[x, y, z]``).

    Per-vertex MLP input (depends on the time-conditioning flags):
      * ``use_time_conditioning=False``: ``[x, y, z, (pe(xyz))]``
      * ``use_time_conditioning=True``, ``use_time_film=False``: ``[t, x, y, z, (pe(xyz))]``
      * ``use_time_conditioning=True``, ``use_time_film=True``: ``[x, y, z, (pe(xyz))]`` + FiLM(t)

    ``pe(xyz)`` is the sinusoidal positional encoding produced by
    :func:`positional_encoding` and is inserted only when
    ``use_positional_encoding=True`` (off by default).

    ``num_hidden_layers`` GELU hidden layers followed by a linear + tanh on the
    3D output. The default of 5 reproduces the original six-Linear-layer MLP.
    """

    def __init__(
        self,
        num_hidden: int,
        use_positional_encoding: bool = False,
        pe_frequencies=None,
        use_time_conditioning: bool = True,
        use_time_film: bool = False,
        time_film_hidden_dim: int = 128,
        num_hidden_layers: int = 5,
    ):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")
        self.use_positional_encoding = use_positional_encoding
        self.use_time_conditioning = use_time_conditioning
        # FiLM is only meaningful when time conditioning is enabled.
        self.use_time_film = use_time_film and use_time_conditioning
        self.num_hidden_layers = num_hidden_layers

        if use_positional_encoding:
            if pe_frequencies is None or len(pe_frequencies) == 0:
                raise ValueError(
                    "use_positional_encoding=True requires a non-empty pe_frequencies list"
                )
            # Frequencies are constants of the model (not learned).
            self.register_buffer(
                'pe_frequencies',
                torch.as_tensor(list(pe_frequencies), dtype=torch.float32),
            )
            pe_dim = 6 * len(pe_frequencies)
        else:
            self.pe_frequencies = None
            pe_dim = 0
        self.pe_dim = pe_dim

        # Input per vertex:
        #   no time conditioning -> [xyz, pe(xyz)]
        #   time concat          -> [t, xyz, pe(xyz)]
        #   FiLM                 -> [xyz, pe(xyz)] + FiLM(t)
        time_concat_dim = 1 if (use_time_conditioning and not self.use_time_film) else 0
        in_dim = time_concat_dim + 3 + pe_dim
        layers = [nn.Linear(in_dim, num_hidden), nn.GELU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(num_hidden, num_hidden), nn.GELU()]
        layers += [nn.Linear(num_hidden, 3), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        # Modulate hidden activations after each GELU, never the last layer.
        self.time_film = (
            TimeFiLM(num_layers_to_modulate=num_hidden_layers, layer_width=num_hidden, hidden_dim=time_film_hidden_dim)
            if self.use_time_film
            else None
        )

    def forward(self, t, x):
        """
        t: scalar time (tensor or float)
        x: [B, N, 3] vertex positions
        returns: [B, N, 3] velocity
        """
        B, N, _ = x.shape
        parts = []
        if self.use_time_conditioning:
            if not torch.is_tensor(t):
                t = torch.tensor(t, dtype=x.dtype, device=x.device)
            else:
                t = t.to(device=x.device, dtype=x.dtype)
            if not self.use_time_film:
                parts.append(t.reshape(1, 1, 1).expand(B, N, 1))
        parts.append(x)
        if self.use_positional_encoding:
            parts.append(positional_encoding(x, self.pe_frequencies))
        inp = torch.cat(parts, dim=-1)
        if self.use_time_film:
            gamma, beta = self.time_film(t)
            film_idx = 0
            h = inp
            # Apply FiLM after each GELU hidden activation.
            for layer in self.net:
                h = layer(h)
                if isinstance(layer, nn.GELU):
                    g = gamma[film_idx].view(1, 1, -1).to(dtype=h.dtype, device=h.device)
                    b = beta[film_idx].view(1, 1, -1).to(dtype=h.dtype, device=h.device)
                    h = g * h + b
                    film_idx += 1
            return h
        return self.net(inp)


class SiameseNet_node_template(nn.Module):
    """
    Neural-ODE deformation model with a GELU MLP velocity field.

    The velocity field depends only on the vertex position (and, optionally,
    time via concatenation or FiLM). The mesh is integrated from the input age
    to the target age with fixed Euler steps; ``self.time`` is the step size
    (``1 / (target_age - input_age)``) and is set by the caller.
    """

    def __init__(
        self,
        node_params,
        use_positional_encoding: bool = False,
        pe_frequencies=None,
        use_time_conditioning: bool = True,
        use_time_film: bool = False,
        time_film_hidden_dim: int = 128,
        num_hidden: int = 256,
        num_hidden_layers: int = 5,
    ):
        super().__init__()

        self.n_steps = node_params['n_steps']
        self.ode_solver = node_params['ode_solver']
        self.n_euler_steps = node_params['n_euler_steps']
        self.time = 0.1
        self.tol = 1e-5
        self.use_positional_encoding = use_positional_encoding
        self.use_time_conditioning = use_time_conditioning
        self.use_time_film = use_time_film and use_time_conditioning
        self.pe_frequencies = (
            tuple(pe_frequencies) if pe_frequencies is not None else None
        )
        self.odefunc = ODEFunc(
            num_hidden=num_hidden,
            use_positional_encoding=use_positional_encoding,
            pe_frequencies=pe_frequencies,
            use_time_conditioning=use_time_conditioning,
            use_time_film=use_time_film,
            time_film_hidden_dim=time_film_hidden_dim,
            num_hidden_layers=num_hidden_layers,
        )

    def forward(self, input_dict):
        """Integrate the input mesh along the learned velocity field.

        Returns:
            vertices: ``[B, N, 3]`` predicted target-age mesh (last ODE state).
            displacement: ``[B, N, 3]`` ``vertices - input vertices``.
            intermediate_meshes: ``[T, B, N, 3]`` all ODE states (input mesh first).
        """
        pred = integrate_trajectory(self.odefunc, input_dict['vertices'], self.time, self.tol)
        intermediate_meshes = pred[..., :3]
        vertices = pred[-1, ..., :3]
        displacement = vertices - input_dict['vertices']
        return vertices, displacement, intermediate_meshes
