"""gunicorn settings used by deploy/start.sh (Docker image, EC2, Cloud Run, the share script)."""


def post_worker_init(worker):
    """Load the models, pick the CPU thread count and run one frame before taking requests,
    so the first camera frame of the first workout isn't slow."""
    try:
        from recognition.pipeline import model_store

        info = model_store.warm_up()
        worker.log.info("Models warmed up in %ss; PyTorch threads %s (pose ms by threads: %s)",
                        info.get("seconds"), info.get("threads"), info.get("ms"))
    except Exception:
        worker.log.exception("Model warm-up failed; models will load on the first frame instead")
