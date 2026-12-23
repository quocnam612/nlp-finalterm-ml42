"""Check the CPU environment and, on request, run a tiny CUDA model."""

import argparse
import json
import platform

import networkx
import sklearn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Require a working CUDA PyTorch runtime")
    args = parser.parse_args()
    versions = {
        "python": platform.python_version(),
        "networkx": networkx.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if args.cuda:
        import torch
        import transformers
        from transformers import Qwen2Config, Qwen2ForCausalLM

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable to PyTorch.")
        config = Qwen2Config(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(config).eval().cuda()
        with torch.inference_mode():
            logits = model(torch.tensor([[1, 2, 3]], device="cuda")).logits
        if not torch.isfinite(logits).all().item():
            raise SystemExit("The CUDA forward pass produced nonfinite logits.")
        versions.update(
            torch=torch.__version__,
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            gpu_memory_mib=torch.cuda.get_device_properties(0).total_memory // 2**20,
            smoke_output_shape=list(logits.shape),
        )
    print(json.dumps(versions, indent=2))
