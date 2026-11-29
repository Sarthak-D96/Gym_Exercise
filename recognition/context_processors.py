"""Template context: the real recognition-engine status for the "● AI ENGINE ..." pill."""

from recognition.pipeline import model_store


def engine_status(request):
    try:
        clf = model_store._active("classifier")
    except Exception:  # database not ready (e.g. during migrations)
        return {"engine_status": None}
    if clf is None or clf.is_dummy:
        return {"engine_status": {"online": False, "label": "Simulation mode"}}
    kind = {"two_stage": "Two-stage model", "torchscript": "Deep model", "sklearn": "Tree model"}.get(clf.name, clf.name)
    return {"engine_status": {"online": True, "label": f"AI engine online · {kind}", "classes": len(clf.classes or [])}}
