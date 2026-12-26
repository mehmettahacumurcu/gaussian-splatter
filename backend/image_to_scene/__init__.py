"""Image-based reconstruction and CPU-only walkable-world packaging."""

__all__ = ["run_image_to_scene"]


def __getattr__(name):
    # Street exports do not require the diffusion, PyTorch or CUDA stack.
    if name == "run_image_to_scene":
        from .runner import run_image_to_scene
        return run_image_to_scene
    raise AttributeError(name)
