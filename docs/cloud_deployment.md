# Cloud Deployment (DeepSeek-V3 / R1)

## Hardware
- **Recommended:** 1 node, 8x H200 (141 GB each, ~1.1 TB). FP8 weights ~700 GB.
- **Alternatives:** 8x B200; or 8x H100 80GB with a 4-bit (AWQ/INT4) checkpoint.
- Ballpark cost: roughly $25-40 per node-hour on rented providers; check current prices. Count the cost before leaving it running, and shut it down when idle.

## Steps
1. Rent the node (any provider with H200s); use a recent CUDA image with vLLM installed.
2. Download weights to fast local NVMe (about 700 GB; allow time).
3. Start: `vllm serve --config configs/vllm.yaml`
4. From your laptop: `ssh -L 8000:127.0.0.1:8000 user@node`
5. Point your client at `http://127.0.0.1:8000/v1`, model `trapeze`, and send `prompts/trapeze_system.txt` as the system message.

## Cheaper path
For testing, use Qwen3-30B-A3B on a single 48-80 GB GPU: set `tensor-parallel-size: 1`, drop `enable-expert-parallel`, and use a few dollars per hour instead.

## Notes
- Settings are starting points; confirm flags against your installed vLLM/SGLang version.
- Never expose the port publicly without an API key and firewall.
