"""Exit code 0 when numpy, scipy and a PyTorch build that really runs on this GPU are present."""
import sys
try:
    import numpy, scipy, torch
    x = torch.randn(2, 3, 84, 84, device='cuda'); torch.nn.Conv2d(3, 8, 8, 4).cuda()(x).sum().item()
    print('Environment OK: torch', torch.__version__, torch.cuda.get_device_name(0))
except Exception as e:
    print('Environment not ready:', type(e).__name__, str(e)[:300]); sys.exit(1)
