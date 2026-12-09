"""Inspección limitada de conjuntos HDF5 y su eje temporal."""
from pathlib import Path

import numpy as np


def inspect_signals(bundle, checks, item):
    for rel in bundle.file_hashes:
        if Path(rel).suffix.lower() not in {".hdf5", ".h5"}:
            continue
        bundle.registry.valid_files.add(rel)
        cite = bundle.registry.register_citation(rel, "")
        try:
            import h5py
            with h5py.File(bundle.folder / rel, "r") as obj:
                datasets = []
                def visit(name, node):
                    if isinstance(node, h5py.Dataset):
                        datasets.append(name)
                        if len(datasets) >= 128:
                            return True
                obj.visititems(visit)
                for name in datasets:
                    array = obj[name]
                    shp = array.shape
                    dcite = bundle.registry.register_citation(rel, f"#/{name}")
                    if (not shp or len(shp) != 1 or array.dtype.kind not in "fi"
                            or not 0 < shp[0] <= 2_000_000 or array.external or array.is_virtual
                            or not {'Xspacing', 'Xunits', 'Npoints'}.issubset(array.attrs)):
                        continue
                    unit = array.attrs['Xunits']
                    if isinstance(unit, bytes):
                        unit = unit.decode('ascii', 'replace')
                    if str(unit).casefold() not in {'s','seconds','second'}:
                        continue
                    dt = float(array.attrs['Xspacing'])
                    if not np.isfinite(dt) or dt <= 0:
                        continue
                    finite = np.isfinite(array[:]).sum()
                    ok = shp[0] == int(array.attrs['Npoints']) == finite
                    checks.append(item("verified" if ok else "failed",
                                       f"{name}: {shp[0]} muestras, {finite} finitas, {1/dt:g} Hz y "
                                       f"{shp[0]*dt:g} s de cobertura. Control de la serie y su eje temporal.",
                                       [dcite], {"signal_structure"}))
                if datasets:
                    summary = ", ".join(datasets[:8])
                    checks.append(item("not_run", f"Inventario HDF5 (hasta 128 datasets): {summary}. "
                                       "No se ejecutó un análisis de detección sobre estas señales.", [cite], {"hdf5"}))
        except (ImportError, OSError, ValueError, TypeError, OverflowError, RuntimeError) as exc:
            checks.append(item("not_run", f"No se pudo completar la lectura HDF5: {exc}", [cite], {"hdf5"}))
