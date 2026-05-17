"""Auto-loader for user-written strategy plugins.

Drop any `*.py` file in this directory that defines a top-level
`register(registry, info)` function. On import of `strategy.py`, every
plugin file is auto-discovered and its strategies are added to the
global registry — they appear in the dashboard sidebar immediately.

Plugins can also declare their own sliders by exporting a `PARAMS` list
of param specs. The dashboard renders these dynamically when the plugin
is selected. Spec format:

    PARAMS = [
        {"name": "threshold", "label": "Confluence threshold", "type": "float",
         "default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05,
         "help": "..."},
        {"name": "use_volume", "label": "Require volume", "type": "bool",
         "default": False, "help": "..."},
        {"name": "exit_mode", "label": "Exit mode", "type": "select",
         "default": "midband", "options": ["midband", "opposite"], "help": "..."},
    ]

A plugin failure is isolated: a broken file logs an error but doesn't
prevent other plugins (or the core strategies) from loading.
"""
from __future__ import annotations
import importlib
import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Per-strategy parameter specs. Populated by load_all() — keyed by the strategy
# name the plugin registered (e.g. "ema_rsi_confluence"), value is the PARAMS
# list straight from the plugin module.
PLUGIN_PARAMS: dict[str, list] = {}

# Sweep axes contributed by plugins for built-in fields they reuse. e.g. a
# plugin that uses ema_fast can declare a SWEEP_AXES entry so the Robustness
# tab can sweep ema_fast for that plugin's strategy too.
PLUGIN_SWEEP_AXES: dict[str, list] = {}


def load_all(registry: dict, info: dict) -> list[str]:
    """Import every plugin in this directory; returns names of loaded modules.

    Side effects:
      - Calls `register(registry, info)` on each plugin.
      - Captures `PARAMS` from each plugin into the module-level PLUGIN_PARAMS
        dict, keyed by the strategy names that plugin registered.
    """
    here = Path(__file__).parent
    loaded: list[str] = []
    for path in sorted(here.glob("*.py")):
        if path.name.startswith("_"):
            continue
        mod_name = f"custom_strategies.{path.stem}"
        try:
            mod = importlib.import_module(mod_name)
            if not hasattr(mod, "register"):
                log.warning("plugin %s has no register() function — skipped", mod_name)
                continue

            # Snapshot which strategies are added by this plugin so we can
            # bind their PARAMS correctly even when one file registers many.
            before = set(registry.keys())
            mod.register(registry, info)
            added = set(registry.keys()) - before

            params = getattr(mod, "PARAMS", None)
            if params and added:
                for s_name in added:
                    PLUGIN_PARAMS[s_name] = params

            sweep_axes = getattr(mod, "SWEEP_AXES", None)
            if sweep_axes and added:
                for s_name in added:
                    PLUGIN_SWEEP_AXES[s_name] = sweep_axes

            loaded.append(path.stem)
            log.info("loaded plugin: %s (added %s)", mod_name, sorted(added))
        except Exception as e:
            log.exception("failed to load plugin %s: %s", mod_name, e)
    return loaded
