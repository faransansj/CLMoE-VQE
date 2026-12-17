"""Protocol D source overlay for native SEMA-CL revision 5a45512.

Integration
-----------
Apply patches/sema-5a45512/0001-execution.patch to an exact native archive;
copy this package and ours_core alongside its main.py. Never edit the original
third_party checkout. Set SEMA_DATA_ROOT to prepared CIFAR/ImageFolder data,
HF_HOME to the prepared timm cache, and HF_HUB_OFFLINE=1 on compute nodes.
CIFAR downloads are disabled in the patched training source.

Training: python main.py --config /absolute/path/run.json
Native SEMA: model_name="sema". FT Adapter: model_name="sema", ft_adapter=true.
Ours: model_name="ours". Preserve all other official fields (including the
native backbone_type names); use one seed per process and distinct run_dir.
Only smoke configs set max_tasks=2, func_epoch=1 and rd_epoch=1.

The native trainer writes run_dir/stage_metrics.jsonl after each eval_task,
before after_task: exact cnn_accy (including all native class-range groups),
nme_accy, cumulative ours_core.metrics.sema_curves, and synchronized resource
measurements. Means are null when <=10 timing batches exist. Ours additionally
records ordered evaluation SHA-256/count and ours_task_<zero-based task>.pth.

Checkpoint format 1 contains strict ExpertBank state, RidgeRouter memory,
class boundaries/order, selected router sample indices, protocol configuration,
and a hash of the exact frozen converted pretrained state. Reload reconstructs
the same pretrained model, checks identity, strictly restores the bank, refits
the router, and reconstructs the native test dataset without training. See
python -m ours_sema.reload --help for the separate-process comparison command.
Uniform ablation uses uniform LoRA deltas and equal-weight disjoint head scores;
native/oracle/random select one head and mask all other classes to -infinity.
Top-k reporting pads unavailable predictions with impossible class -1 (needed
when the first R50/A50 stage contains only four classes); top1 is unchanged.
"""
