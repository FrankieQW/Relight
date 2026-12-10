PYTHONPATH=src python infer_ambient.py \
    /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/ambient.exr \
    /home/frankie/programs/Relight/backup/checkpoint/wo_bias_only_ambient/checkpoint-23500 \
    /home/frankie/programs/Relight/results/23500_2.png\
    --config /home/frankie/programs/Relight/configs/train.yaml

# PYTHONPATH=src python visualize_ambient_training_sweep.py \
#     /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0000ecca9a234cae994be239f6fec552_2456874851_v01/ambient.exr \
#     --config /home/frankie/programs/Relight/configs/train.yaml\
#     /home/frankie/programs/Relight/results/source3.png

# python infer_diffuse.py \
#     /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/ambient.exr \
#     /home/frankie/programs/Relight/outputs/flux_kontext_tokenlight_lora_no_text/checkpoint-13000 \
#     /home/frankie/programs/Relight/results/diffuse_9.8.1_13000.png \
#     --config ../configs/train.yaml \
#     --source-level 0.0

python visualize_diffuse_training_sweep.py \
    /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/ambient.exr \
    /home/frankie/programs/Relight/results/diffuse_training_sweep.png \
#in_scene_light
# bash ../scripts/infer.sh \
#     --lora /home/frankie/programs/Relight/outputs/flux_kontext_tokenlight_lora_no_text/best_checkpoint \
#     --source /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/ambient.exr \
#     --output /home/frankie/programs/Relight/results/in_scene.png \
#     --task in_scene_light \
#     --fixture-mask /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/in_scene_lights/fixture_000_mask.png \
#     --fixture-rgb 1.0,0.8,0.5 \
#     --fixture-intensity 1.5 \
#     --fixture-transition 1.0

#ambient
# bash ../scripts/infer.sh \
#   --lora /home/frankie/programs/Relight/outputs/flux_kontext_tokenlight_lora_no_text/best_checkpoint \
#   --source /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/ambient.exr \
#   --output /home/frankie/programs/Relight/results/test.png \
#   --task ambient_scale \
#   --ambient-scale 0.75

#Global diffuse
# bash ../scripts/infer.sh \
#   --lora /home/frankie/programs/Relight/outputs/flux_kontext_tokenlight_lora_no_text/best_checkpoint \
#   --source /home/frankie/data/tokenlight_1000obj_960_in_scene/components/0a8e6d5852dc478f8e9ddc6800ed818e_4966917c77_v00/ambient.exr \
#   --output /home/frankie/programs/Relight/results/diffuse.png \
#   --task global_diffuse \
#   --source-diffuse 0.2 \
#   --target-diffuse 1.0

#Add light
# bash scripts/infer.sh \
#   --lora /path/to/final \
#   --source /path/to/source.exr \
#   --output /path/to/result.png \
#   --task add_light \
#   --light '0.2,-0.1,0.8,1.0,0.7,0.4,1.2,0.1'