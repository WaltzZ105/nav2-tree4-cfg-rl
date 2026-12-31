"""Accept pinned source checkouts as well as installed Habitat 0.2.4 packages."""
from importlib.metadata import version, PackageNotFoundError


def validate(name, module):
    runtime = getattr(module, "__version__", None)
    try:
        installed = version(name)
    except PackageNotFoundError:
        installed = None
    seen = {str(v) for v in (runtime, installed) if v is not None}
    if seen != {"0.2.4"}:
        raise RuntimeError(f"Expected {name} 0.2.4, found runtime={runtime}, installed={installed}")


if __name__ == "__main__":
    from job import name_job
    name_job()
    import habitat
    import habitat_sim
    import measures
    validate("habitat-lab", habitat)
    validate("habitat-sim", habitat_sim)
    print("Habitat-Lab and Sim 0.2.4 imported")
