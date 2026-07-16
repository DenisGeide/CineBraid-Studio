from __future__ import annotations

from comfy.cli_args import args

# Some comfy-env plugins auto-enable SageAttention after CLI parsing. On this
# portable build Sage cannot compile, so honor the explicitly requested backend.
if args.use_pytorch_cross_attention:
    args.use_sage_attention = False
    args.use_flash_attention = False
    print("[Syntx] Enforcing requested PyTorch attention backend")
