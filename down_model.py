# from transformers import AutoModel

# model_name = "mistralai/Mistral-7B-v0.1"
# model = AutoModel.from_pretrained(model_name)

# model.save_pretrained("/home/anhld48/Working/my_dskd/dskd_ot_rationale/model_hub/mistral/mistral-7b-v0.1")










from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mistralai/Mistral-7B-v0.1",
    local_dir="/home/anhld48/Working/my_dskd/dskd_ot_rationale/model_hub/mistral/mistral-7b-v0.1",  # thay bằng path thực tế
    local_dir_use_symlinks=False
)