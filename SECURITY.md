# Security Policy

WXY-JEPA is a research prototype: it trains small models on synthetic 2D
domains and runs CPU planning. It is not intended for deployment in
safety-critical systems.

## Reporting a vulnerability

If you find a security issue (for example, unsafe checkpoint loading or a
supply-chain problem), please open a private report or contact a maintainer
rather than filing a public issue with exploit details.

## Notes on checkpoints

- Only load `.pt` checkpoints from sources you trust. This project uses
  `torch.load(..., map_location="cpu")` with `weights_only=True` where
  supported, but older PyTorch versions default to pickle-based loading.
- No network access, telemetry, or external data download is performed by the
  training or evaluation code.