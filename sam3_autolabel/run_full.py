import warnings, logging, sys, time, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, '/path/to/workspace/sam3_autolabel')
import sam3_label as S
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
for n in ("httpx", "urllib3", "huggingface_hub", "transformers"):
    logging.getLogger(n).setLevel(logging.WARNING)
t0 = time.time()
cfg = S.Config(
    video_dir="/path/to/workspace/clips",
    output_root="/path/to/workspace/sam3_autolabel/output",
    stride=30, chunk_frames=100, conf_threshold=0.5,
    video_glob="segment_*.mp4")
res = S.run_all(cfg, device="cuda", dtype="bfloat16")
print(f"\nwall {(time.time()-t0)/60:.1f} min | peak GPU {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
