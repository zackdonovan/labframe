"""Cheap real-hardware rigs Labframe ships firmware for, and their virtual twins.

``labframe.rigs.labframe_rig``  the rig firmware's protocol logic (``Rig``); byte-identical
                                to ``firmware/pico/labframe_rig.py``, which runs on the Pico.
``labframe.rigs.pico_sim``      a virtual Pico rig served over a pseudo-terminal or TCP:
                                ``python -m labframe.rigs.pico_sim --pty``.

See docs/hardware-rig.md for building the real one.
"""

from labframe.rigs.labframe_rig import VERSION, Rig

__all__ = ["VERSION", "Rig"]
