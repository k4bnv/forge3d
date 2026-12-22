"""SPAR3D imports this only for its demo; Forge3D removes backgrounds itself."""


class Remover:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("background removal is handled by backend.imaging")
