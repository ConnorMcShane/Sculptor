"""Pure mesh operations for the AI edit feature. No FastAPI imports.

Public surface:
  apply(name, mesh, **params) -> OpResult   run one operation (see ops.OPERATIONS)
  TOOLS                                      LLM tool definitions (see tools.py)
  rebake(old, new, fill)                     texture transfer, used by topology changes
  render / contact_sheet / unproject         headless views for the model and the vision step
  load_glb / save_glb                        GLB in and out
"""
from .core import OpError, OpResult
from .io import load_glb, save_glb
from .ops import OPERATIONS, apply
from .render import VIEW_NAMES, contact_sheet, render, unproject
from .texture import rebake
from .tools import TOOLS

__all__ = [
    "OpError",
    "OpResult",
    "OPERATIONS",
    "TOOLS",
    "VIEW_NAMES",
    "apply",
    "contact_sheet",
    "load_glb",
    "rebake",
    "render",
    "save_glb",
    "unproject",
]
