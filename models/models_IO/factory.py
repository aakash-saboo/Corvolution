"""Construction of the velocity-field model and the growth corrector from config sections.

Shared by ``main_IO_onlyNODE.py`` (training) and ``main_testing.py`` (testing) so
that both rebuild exactly the same architecture from the same config values.
"""

from models.models_IO.growth_corrector import GrowthCorrector
from models.models_IO.growth_corrector_anisotropic import GrowthCorrectorAnisotropic
from models.models_IO.siamesenet_node import SiameseNet_node_template
from models.models_IO.siamesenet_siren import SiameseNet_node_siren
from models.models_IO.siamesenet_siren_modulated import SiameseNet_node_siren_modulated


def build_velocity_model(train_args, node_params, gelu_node_params, siren_params):
    """Build the Neural-ODE deformation model selected by ``train_args['use_siren']``.

    * ``use_siren: true``  -> SIREN velocity MLP (post-activation FiLM, or
      pre-activation FiLM when ``siren_params.siren_preactivation_film``).
    * ``use_siren: false`` -> GELU velocity MLP configured by ``gelu_node_params``.
    """
    use_pe = train_args.get('use_positional_encoding', False)
    pe_frequencies = train_args['pe_frequencies'] if use_pe else None
    pe_msg = (
        f" + pe(xyz) [{len(pe_frequencies)} freqs -> {6 * len(pe_frequencies)} extra dims: {pe_frequencies}]"
        if use_pe else ""
    )

    if train_args.get('use_siren', False):
        preactivation = siren_params.get('siren_preactivation_film', False)
        model_cls = SiameseNet_node_siren_modulated if preactivation else SiameseNet_node_siren
        use_time = siren_params.get('siren_use_time_conditioning', True)
        use_film = siren_params.get('siren_use_time_film', False)
        net = model_cls(
            node_params=node_params,
            use_positional_encoding=use_pe,
            pe_frequencies=pe_frequencies,
            siren_f_om=siren_params['siren_f_om'],
            siren_h_om=siren_params['siren_h_om'],
            siren_last_layer_zero_init=siren_params['siren_last_layer_zero_init'],
            siren_use_output_tanh=siren_params['siren_use_output_tanh'],
            siren_use_time_conditioning=use_time,
            siren_use_time_film=use_film,
            siren_time_film_hidden_dim=siren_params['siren_time_film_hidden_dim'],
            num_hidden_layers=siren_params['siren_num_hidden_layers'],
            siren_outmost_layer_linear=siren_params.get('siren_outmost_layer_linear', False),
        )
        use_film = use_film and use_time
        film_placement = "pre-activation FiLM" if preactivation else "post-activation FiLM"
        if not use_time:
            conditioning = '[xyz]'
        elif use_film:
            conditioning = '[xyz] + FiLM(t)'
        else:
            conditioning = '[t, xyz]'
        print(
            f"Velocity field ({model_cls.__name__}): {conditioning}{pe_msg} | "
            f"f_om={siren_params['siren_f_om']}, h_om={siren_params['siren_h_om']}, "
            f"num_hidden_layers={siren_params['siren_num_hidden_layers']}, "
            f"last_layer_zero_init={siren_params['siren_last_layer_zero_init']}, "
            f"outmost_layer_linear={siren_params.get('siren_outmost_layer_linear', False)}, "
            f"use_output_tanh={siren_params['siren_use_output_tanh']}, "
            f"use_time_conditioning={use_time}, use_time_film={use_film}"
            + (f" ({film_placement})" if use_film else "")
            + f", time_film_hidden_dim={siren_params['siren_time_film_hidden_dim']}"
        )
        return net

    use_time = gelu_node_params.get('use_time_conditioning', True)
    use_film = gelu_node_params.get('use_time_film', False) and use_time
    net = SiameseNet_node_template(
        node_params=node_params,
        use_positional_encoding=use_pe,
        pe_frequencies=pe_frequencies,
        use_time_conditioning=use_time,
        use_time_film=use_film,
        time_film_hidden_dim=gelu_node_params.get('time_film_hidden_dim', 128),
        num_hidden=gelu_node_params['num_hidden'],
        num_hidden_layers=gelu_node_params['num_hidden_layers'],
    )
    if not use_time:
        conditioning = '[xyz]'
    elif use_film:
        conditioning = '[xyz] + FiLM(t)'
    else:
        conditioning = '[t, xyz]'
    print(
        f"Velocity field (GELU MLP): {conditioning}{pe_msg} | "
        f"num_hidden={gelu_node_params['num_hidden']}, "
        f"num_hidden_layers={gelu_node_params['num_hidden_layers']}, "
        f"use_time_conditioning={use_time}, use_time_film={use_film}"
        + (f", time_film_hidden_dim={gelu_node_params.get('time_film_hidden_dim', 128)}" if use_film else "")
    )
    return net


def build_growth_corrector(growth_corrector_params):
    """Build the (isotropic or anisotropic) growth corrector from ``growth_corrector_params``.

    Returns ``(module, corrector_type)``.
    """
    use_time = growth_corrector_params.get('use_time_conditioning', True)
    use_film = growth_corrector_params.get('use_time_film', False) and use_time
    corrector_type = growth_corrector_params.get('corrector_type', 'isotropic')
    kwargs = dict(
        num_hidden=growth_corrector_params['num_hidden'],
        num_layers=growth_corrector_params['num_layers'],
        use_time_conditioning=use_time,
        use_time_film=use_film,
        time_film_hidden_dim=growth_corrector_params.get('time_film_hidden_dim', 128),
    )
    if corrector_type == 'anisotropic':
        kwargs['max_anisotrophy'] = growth_corrector_params.get('max_anisotrophy', 1.0)
        module = GrowthCorrectorAnisotropic(**kwargs)
        print(f"Growth corrector type: anisotropic (max_anisotrophy={kwargs['max_anisotrophy']})")
    else:
        module = GrowthCorrector(**kwargs)
        print("Growth corrector type: isotropic")
    if not use_time:
        print("Growth corrector input: [xyz] (no time conditioning)")
    elif use_film:
        print("Growth corrector input: [xyz] + FiLM(t)")
    else:
        print("Growth corrector input: [t, xyz]")
    return module, corrector_type
