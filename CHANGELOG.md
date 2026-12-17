# 0.2.0rc1 · Standalone release candidate

This distribution includes the core and the optional Device Connect adapter. Use a fresh environment to avoid conflicts with older editable installations.

- Added the typed Keysight 34461A DC voltage driver and a two-device TCP example with a check against the supply's command log.
- Added below-threshold interlocks, ordered shutdown and a simulated gate-disable check. Limited the experimental network gateway to simulated devices.
- Exposed approval, fault and interlock types at package level. Packaged the calibration YAML, SCPI profiles and console commands together.
- Raised the minimum Python version to 3.11. Device Connect remains an optional dependency.
