"""SiameseNet NODE variant with a *pre-activation* modulated SIREN velocity MLP.

This is a sibling of ``models/models_IO/siamesenet_siren.py``. The only
difference is *where* the time-FiLM modulation is applied inside each SIREN
hidden layer:

  * ``siamesenet_siren.py`` (post-activation): ``gamma * sin(omega * W @ x) + beta``
    — the FiLM scale/shift is applied to the *output* of the sine activation.
  * this file (pre-activation): ``sin(gamma * (omega * W @ x) + beta)``
    — the FiLM scale/shift is applied to the values that *go into* the sine
    activation (i.e. the pre-activation), before ``sin`` is taken.

Everything else (depth, widths, weight init, ODE integration, forward API)
matches ``siamesenet_siren.py`` so this model is a drop-in replacement.

Depth matches ``ODEFunc`` in ``siamesenet_node.py``:
  - ``num_hidden_layers`` hidden transforms (sin activations)
  - 1 output layer (linear or zero-init sine) + optional ``tanh`` on the 3-D velocity
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional

from models.models_IO.siamesenet_node import integrate_trajectory, positional_encoding


class SineLayer(nn.Module):
    """Single SIREN layer: ``sin(omega * W @ x + b)``.

    Exposes :meth:`preactivation` (``omega * (W @ x + b)``) separately from the
    ``sin`` so that callers can modulate the pre-activation before applying the
    sine non-linearity.
    """

    def __init__(
        self,
        in_feat: int,
        out_feat: int,
        bias: bool = True,
        is_first: bool = False,
        omega: float = 30.0,
        is_last: bool = False,
    ):
        super().__init__()
        self.omega = float(omega)
        self.is_first = is_first
        self.in_features = in_feat
        self.out_features = out_feat
        self.linear = nn.Linear(in_feat, out_feat, bias=bias)
        if is_last:
            self._init_last_layer_zero()
        else:
            self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
                self.linear.weight.uniform_(-bound, bound)
            else:
                bound = np.sqrt(6.0 / self.in_features) / self.omega
                self.linear.weight.uniform_(-bound, bound)

    def _init_last_layer_zero(self) -> None:
        with torch.no_grad():
            self.linear.weight.zero_()
            if self.linear.bias is not None:
                self.linear.bias.zero_()

    def preactivation(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``omega * (W @ x + b)`` — the value fed into ``sin``."""
        return self.omega * self.linear(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.preactivation(x))


class TimeFiLM(nn.Module):
    """3-layer GELU MLP mapping scalar time -> FiLM (gamma, beta)."""

    def __init__(
        self,
        num_layers_to_modulate: int,
        layer_width: int,
        hidden_dim: int = 128,
    ):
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
        # Start from identity FiLM: gamma=1, beta=0.
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, t: torch.Tensor):
        # t is scalar or tensor -> reshape to [1, 1]
        t_in = t.reshape(1, 1)
        gb = self.net(t_in).reshape(
            self.num_layers_to_modulate,
            2,
            self.layer_width,
        )  # [L,2,H]
        gamma_delta = gb[:, 0, :]
        beta = gb[:, 1, :]
        gamma = 1.0 + gamma_delta
        return gamma, beta


class SirenMLPModulated(nn.Module):
    """``num_hidden_layers`` hidden SIREN layers + output, with pre-activation FiLM.

    Identical to ``siamesenet_siren.SirenMLP`` except that when
    ``use_time_film=True`` the FiLM scale/shift is applied to the *pre-activation*
    of each hidden layer (``sin(gamma * (omega * W @ x) + beta)``) instead of to
    the post-activation output.

    The default of 5 matches the original depth of ``ODEFunc.net``.
    """

    def __init__(
        self,
        in_dim: int,
        num_hidden: int,
        out_dim: int,
        f_om: float = 30.0,
        h_om: float = 30.0,
        last_layer_zero_init: bool = False,
        apply_output_tanh: bool = True,
        use_time_film: bool = False,
        time_film_hidden_dim: int = 128,
        num_hidden_layers: int = 5,
        outmost_layer_linear: bool = False,
    ):
        super().__init__()
        if num_hidden_layers < 1:
            raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")
        self.apply_output_tanh = apply_output_tanh
        self.use_time_film = use_time_film
        self.layer0 = SineLayer(
            in_dim, num_hidden, is_first=True, omega=f_om
        )
        self.hidden_layers = nn.ModuleList(
            [
                SineLayer(num_hidden, num_hidden, is_first=False, omega=h_om)
                for _ in range(num_hidden_layers - 1)
            ]
        )
        if outmost_layer_linear:
            # Plain linear output layer. When last_layer_zero_init is True the
            # weights/bias are zeroed (zero velocity at init); otherwise the
            # SIREN-style linear init is used.
            self.out_layer = nn.Linear(num_hidden, out_dim, bias=True)
            if last_layer_zero_init:
                self._init_linear_output_zero()
            else:
                self._init_linear_output(h_om)
            self._out_is_sine = False
        elif last_layer_zero_init:
            self.out_layer = SineLayer(
                num_hidden, out_dim, is_first=False, omega=h_om, is_last=True
            )
            self._out_is_sine = True
        else:
            self.out_layer = nn.Linear(num_hidden, out_dim, bias=True)
            self._init_linear_output(h_om)
            self._out_is_sine = False
        # Modulate all hidden layers (layer0 + hidden_layers), never the last.
        self.num_film_layers = 1 + len(self.hidden_layers)
        self.time_film = (
            TimeFiLM(
                num_layers_to_modulate=self.num_film_layers,
                layer_width=num_hidden,
                hidden_dim=time_film_hidden_dim,
            )
            if use_time_film
            else None
        )

    def _init_linear_output(self, omega: float) -> None:
        with torch.no_grad():
            bound = np.sqrt(6.0 / self.out_layer.in_features) / omega
            self.out_layer.weight.uniform_(-bound, bound)

    def _init_linear_output_zero(self) -> None:
        with torch.no_grad():
            self.out_layer.weight.zero_()
            if self.out_layer.bias is not None:
                self.out_layer.bias.zero_()

    def forward(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_time_film:
            if t is None:
                raise ValueError(
                    "SirenMLPModulated(use_time_film=True) requires scalar t in forward()"
                )
            gamma, beta = self.time_film(t)
        else:
            gamma = beta = None

        # First hidden layer: modulate the pre-activation, then apply sin.
        pre = self.layer0.preactivation(x)
        if self.use_time_film:
            pre = (
                gamma[0].view(1, 1, -1).to(dtype=pre.dtype, device=pre.device) * pre
                + beta[0].view(1, 1, -1).to(dtype=pre.dtype, device=pre.device)
            )
        x = torch.sin(pre)

        for idx, layer in enumerate(self.hidden_layers, start=1):
            pre = layer.preactivation(x)
            if self.use_time_film:
                pre = (
                    gamma[idx].view(1, 1, -1).to(dtype=pre.dtype, device=pre.device) * pre
                    + beta[idx].view(1, 1, -1).to(dtype=pre.dtype, device=pre.device)
                )
            x = torch.sin(pre)

        x = self.out_layer(x)
        if self.apply_output_tanh:
            x = torch.tanh(x)
        return x


class ODEFuncSirenModulated(nn.Module):
    """
    ODE rhs with a pre-activation modulated SIREN velocity MLP.

    Same inputs / state layout as ``ODEFunc`` / ``ODEFuncSiren``.

    Per-vertex MLP input (depends on time-conditioning flags):
      * ``use_time_conditioning=False``: ``[x, y, z, (pe(xyz))]``
      * ``use_time_conditioning=True``, ``use_time_film=False``: ``[t, x, y, z, (pe(xyz))]``
      * ``use_time_conditioning=True``, ``use_time_film=True``: ``[x, y, z, (pe(xyz))]`` + FiLM(t)
    """

    def __init__(
        self,
        num_hidden: int,
        use_positional_encoding: bool = False,
        pe_frequencies=None,
        f_om: float = 30.0,
        h_om: float = 30.0,
        last_layer_zero_init: bool = False,
        use_time_conditioning: bool = True,
        use_time_film: bool = False,
        time_film_hidden_dim: int = 128,
        use_output_tanh: bool = True,
        num_hidden_layers: int = 5,
        outmost_layer_linear: bool = False,
    ):
        super().__init__()
        self.use_positional_encoding = use_positional_encoding
        self.use_time_conditioning = use_time_conditioning

        if use_positional_encoding:
            if pe_frequencies is None or len(pe_frequencies) == 0:
                raise ValueError(
                    "use_positional_encoding=True requires a non-empty pe_frequencies list"
                )
            self.register_buffer(
                'pe_frequencies',
                torch.as_tensor(list(pe_frequencies), dtype=torch.float32),
            )
            pe_dim = 6 * len(pe_frequencies)
        else:
            self.pe_frequencies = None
            pe_dim = 0
        self.pe_dim = pe_dim

        # FiLM is only meaningful when time conditioning is enabled.
        self.use_time_film = use_time_film and use_time_conditioning
        # Concatenate t only when time conditioning is on and FiLM is off.
        time_concat_dim = 1 if (use_time_conditioning and not self.use_time_film) else 0
        in_dim = time_concat_dim + 3 + pe_dim
        self.net = SirenMLPModulated(
            in_dim=in_dim,
            num_hidden=num_hidden,
            out_dim=3,
            f_om=f_om,
            h_om=h_om,
            last_layer_zero_init=last_layer_zero_init,
            apply_output_tanh=use_output_tanh,
            use_time_film=self.use_time_film,
            time_film_hidden_dim=time_film_hidden_dim,
            num_hidden_layers=num_hidden_layers,
            outmost_layer_linear=outmost_layer_linear,
        )

    def forward(self, t, x):
        """t: scalar time; x: [B, N, 3] vertex positions; returns [B, N, 3] velocity."""
        B, N, _ = x.shape
        parts = []
        if self.use_time_conditioning:
            if not torch.is_tensor(t):
                t = torch.tensor(t, dtype=x.dtype, device=x.device)
            else:
                t = t.to(device=x.device, dtype=x.dtype)
            if not self.use_time_film:
                t_part = t.reshape(1, 1, 1).expand(B, N, 1)
                parts.append(t_part)
        else:
            t = None
        parts.append(x)
        if self.use_positional_encoding:
            parts.append(positional_encoding(x, self.pe_frequencies))
        inp = torch.cat(parts, dim=-1)
        return self.net(inp, t=t)


class SiameseNet_node_siren_modulated(nn.Module):
    """
    Neural-ODE deformation model with a pre-activation modulated SIREN velocity field.

    Drop-in replacement for ``SiameseNet_node_siren`` / ``SiameseNet_node_template`` (same
    forward API). The FiLM modulation is applied to the pre-activation of each hidden SIREN
    layer (``sin(gamma * (omega * W @ x) + beta)``) rather than to its output.
    """

    def __init__(
        self,
        node_params,
        use_positional_encoding: bool = False,
        pe_frequencies=None,
        siren_f_om: float = 30.0,
        siren_h_om: float = 30.0,
        siren_last_layer_zero_init: bool = False,
        siren_use_time_conditioning: bool = True,
        siren_use_time_film: bool = False,
        siren_time_film_hidden_dim: int = 128,
        siren_use_output_tanh: bool = True,
        num_hidden: int = 256,
        num_hidden_layers: int = 5,
        siren_outmost_layer_linear: bool = False,
    ):
        super().__init__()

        self.n_steps = node_params['n_steps']
        self.ode_solver = node_params['ode_solver']
        self.n_euler_steps = node_params['n_euler_steps']
        self.time = 0.1
        self.tol = 1e-5

        self.use_positional_encoding = use_positional_encoding
        self.pe_frequencies = (
            tuple(pe_frequencies) if pe_frequencies is not None else None
        )

        self.odefunc = ODEFuncSirenModulated(
            num_hidden=num_hidden,
            use_positional_encoding=use_positional_encoding,
            pe_frequencies=pe_frequencies,
            f_om=siren_f_om,
            h_om=siren_h_om,
            last_layer_zero_init=siren_last_layer_zero_init,
            use_time_conditioning=siren_use_time_conditioning,
            use_time_film=siren_use_time_film,
            time_film_hidden_dim=siren_time_film_hidden_dim,
            use_output_tanh=siren_use_output_tanh,
            num_hidden_layers=num_hidden_layers,
            outmost_layer_linear=siren_outmost_layer_linear,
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
