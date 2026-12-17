"""LabFrame as an independent adapter for the Model Hardware Standard (MHS).

* :mod:`labframe_mhs.sim`        simulated magnetometer calibration bench (laser, coil driver,
                                  function generator, camera) built on one physical model
* :mod:`labframe_mhs.protocols`  Zeeman scan and coil-calibration protocols (registered with LabFrame)
* :mod:`labframe_mhs.reference`  MHS-style device reference files generated from LabFrame envelopes
* :mod:`labframe_mhs.gateway`    exposes each simulated instrument as an MHS device over
                                  Device Connect (the networking layer Arm contributed to MHS)
* :mod:`labframe_mhs.demo`       a scripted agent that calibrates the coils using only MHS agent tools
"""

from labframe import __version__ as __version__
