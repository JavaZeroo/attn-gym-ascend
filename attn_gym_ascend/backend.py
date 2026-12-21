"""Register only operations that the installed Attention Gym actually dispatches."""


def register() -> None:
    from attn_gym import backends

    from .gdn import chunk_gdn
    from .indexer import lightning_indexer
    from .kda import chunk_kda
    from .primitives import gate_transform, l2norm
    from .short_conv import causal_conv1d
    from .swa import gather_attn

    # The first version of the registry supports just the two chunk ops. It
    # accepts arbitrary names, even for calls that would never reach a handler.
    supported = getattr(backends, "SUPPORTED_OPS", ("chunk_gdn", "chunk_kda"))
    handlers = {
        "chunk_gdn": chunk_gdn,
        "chunk_kda": chunk_kda,
        "gate_transform": gate_transform,
        "l2norm": l2norm,
        "causal_conv1d": causal_conv1d,
        "lightning_indexer": lightning_indexer,
        "gather_attn": gather_attn,
    }
    if set(supported).intersection(
        {"causal_conv1d_decode", "recurrent_gdn_decode", "recurrent_kda_decode"}
    ):
        from .decode import causal_conv1d_decode, recurrent_gdn_decode, recurrent_kda_decode

        handlers.update(
            causal_conv1d_decode=causal_conv1d_decode,
            recurrent_gdn_decode=recurrent_gdn_decode,
            recurrent_kda_decode=recurrent_kda_decode,
        )
    if set(supported).intersection({"paged_causal_conv1d", "paged_chunk_gdn", "paged_chunk_kda"}):
        from .paged import paged_causal_conv1d, paged_chunk_gdn, paged_chunk_kda

        handlers.update(
            paged_causal_conv1d=paged_causal_conv1d,
            paged_chunk_gdn=paged_chunk_gdn,
            paged_chunk_kda=paged_chunk_kda,
        )
    if set(supported).intersection(
        {"paged_lightning_indexer", "paged_mla_decode", "paged_sparse_decode"}
    ):
        from .cache import paged_lightning_indexer, paged_mla_decode, paged_sparse_decode

        handlers.update(
            paged_lightning_indexer=paged_lightning_indexer,
            paged_mla_decode=paged_mla_decode,
            paged_sparse_decode=paged_sparse_decode,
        )
    for name, handler in handlers.items():
        if name in supported:
            backends.register_device_backend(name, "npu", handler)
