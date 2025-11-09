from datasets import load_dataset

# 设置保存路径
save_path = "/data/iwslt2017-en-de"  # 可以改成你想保存的路径

print("🚀 开始下载 IWSLT2017 英↔德 翻译数据集...")
dataset = load_dataset("IWSLT/iwslt2017", "iwslt2017-en-de",trust_remote_code=True)

print("✅ 下载完成，数据划分如下：")
print(dataset)

print(f"💾 正在保存到 {save_path} ...")
dataset.save_to_disk(save_path)

print("🎉 数据集已保存完毕，可用以下方式加载：")
print(f"from datasets import load_from_disk\n"
      f"dataset = load_from_disk('{save_path}')")
