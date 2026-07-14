"""Non-notebook batch workflow for the essential ROMS diagnostics."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as cfg
import roms_tools as rt


def main():
    ds = rt.open_roms(cfg.DATA_FILE)
    try:
        pd.Series(rt.dataset_summary(ds), name="value").to_csv(cfg.TABLE_DIR / "dataset_summary.csv")
        rt.variable_inventory(ds).to_csv(cfg.TABLE_DIR / "variable_inventory.csv", index=False)
        rt.scalar_statistics(ds, ["temp", "salt", "rho", "zeta"]).to_csv(
            cfg.TABLE_DIR / "scalar_statistics.csv", index=False
        )

        for name in ("temp", "salt", "zeta"):
            if name not in ds:
                continue
            levels = ("surface", "bottom") if "s_rho" in ds[name].dims else ("surface",)
            for level in levels:
                fig, ax = plt.subplots(figsize=(8, 7))
                rt.plot_map(ds, name, cfg.MAP_TIME_INDEX, level, ax=ax, cmap="turbo")
                rt.save_figure(fig, cfg.FIGURE_DIR / f"map_{name}_{level}.png", cfg.FIGURE_DPI)
                plt.close(fig)

        if "u" in ds and "v" in ds:
            fig, ax = plt.subplots(figsize=(8, 7))
            rt.plot_currents(
                ds, cfg.MAP_TIME_INDEX, "surface",
                stride=cfg.QUIVER_STRIDE, ax=ax,
            )
            rt.save_figure(fig, cfg.FIGURE_DIR / "surface_currents.png", cfg.FIGURE_DPI)
            plt.close(fig)

        print(f"Done. Figures: {cfg.FIGURE_DIR}\nTables: {cfg.TABLE_DIR}")
    finally:
        ds.close()


if __name__ == "__main__":
    main()
