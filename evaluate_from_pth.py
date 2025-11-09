import os
import torch
from torch.utils.data import DataLoader
import sentencepiece as spm
from datasets import load_from_disk
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu
import nltk
import time

from transformer import SimpleTransformer, prepare_pairs_bpe, collate_fn, evaluate_bleu_and_samples

nltk.download('punkt')


def load_iwslt_test(local_path="/opt/data/private/lionel/transformer/data/iwslt2017-en-de"):
    """只加载测试集"""
    dataset_dict = load_from_disk(local_path)
    data = []
    ds = dataset_dict["test"]
    print("🔄 Loading test split...")
    for ex in tqdm(ds, desc="Processing test", ncols=100):
        if 'translation' in ex:
            en = ex['translation'].get('en', '')
            de = ex['translation'].get('de', '')
        else:
            en = ex.get('en', '')
            de = ex.get('de', '')
        if en and de:
            data.append((en, de))
    return data


def evaluate_from_checkpoints():
    # ---------- 数据 & SentencePiece 加载 ----------
    bpe_dir = "/opt/data/private/lionel/transformer/data/bpe"
    data_path = "/opt/data/private/lionel/transformer/data/iwslt2017-en-de"
    test_pairs = load_iwslt_test(data_path)

    sp_src = spm.SentencePieceProcessor()
    sp_tgt = spm.SentencePieceProcessor()
    sp_src.load(os.path.join(bpe_dir, "sp_en.model"))
    sp_tgt.load(os.path.join(bpe_dir, "sp_de.model"))

    pad_idx = sp_tgt.piece_to_id("<pad>")
    sos_idx = sp_tgt.piece_to_id("<sos>")
    eos_idx = sp_tgt.piece_to_id("<eos>")

    test_data = prepare_pairs_bpe(test_pairs, sp_src, sp_tgt, eos_idx)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False,
                             collate_fn=lambda x: collate_fn(x, pad_idx, sos_idx))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ---------- 要评估的模型列表 ----------
    model_configs = [
        {'path': 'results/model_heads8_layers4_posTrue.pth', 'n_heads': 8, 'n_layers': 4, 'use_pos': True},
        {'path': 'results/model_heads4_layers4_posTrue.pth', 'n_heads': 4, 'n_layers': 4, 'use_pos': True},
        {'path': 'results/model_heads2_layers4_posTrue.pth', 'n_heads': 2, 'n_layers': 4, 'use_pos': True},
        {'path': 'results/model_heads8_layers4_posFalse.pth', 'n_heads': 8, 'n_layers': 4, 'use_pos': False},
    ]

    results = []
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"final_bleu_results_{timestamp}.txt")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("📘 Transformer Evaluation Results\n")
        f.write("=" * 70 + "\n\n")

        for cfg in model_configs:
            print(f"\n🔍 Evaluating {cfg['path']} ...")
            if not os.path.exists(cfg['path']):
                msg = f"❌ File not found: {cfg['path']}\n"
                print(msg)
                f.write(msg + "\n")
                continue

            model = SimpleTransformer(
                src_vocab_size=len(sp_src),
                tgt_vocab_size=len(sp_tgt),
                d_model=256,
                n_layers=cfg['n_layers'],
                n_heads=cfg['n_heads'],
                d_ff=1024,
                max_len=1024,
                dropout=0.1,
                use_pos_encoding=cfg['use_pos']
            ).to(device)

            model.load_state_dict(torch.load(cfg['path'], map_location=device))
            model.eval()

            start_time = time.time()
            bleu, samples = evaluate_bleu_and_samples(model, test_loader, pad_idx, sp_src, sp_tgt, sos_idx, eos_idx)
            elapsed = (time.time() - start_time) / 60

            results.append((cfg['path'], bleu))
            model_name = os.path.basename(cfg['path'])
            print(f"✅ {model_name}: BLEU = {bleu * 100:.2f}")

            # --- 保存结果到文件 ---
            f.write(f"Model: {model_name}\n")
            f.write(f"Config: heads={cfg['n_heads']}, layers={cfg['n_layers']}, pos_enc={cfg['use_pos']}\n")
            f.write(f"BLEU = {bleu * 100:.2f}\n")
            f.write(f"Time = {elapsed:.2f} min\n\n")

            f.write("Sample Translations:\n")
            for src, hyp, ref in samples[:5]:  # 只保存前5条示例
                f.write(f"[SRC] {src}\n")
                f.write(f"[PRED] {hyp}\n")
                f.write(f"[REF] {ref}\n\n")
            f.write("-" * 70 + "\n\n")

        # ---------- 汇总结果 ----------
        f.write("\n📊 Final BLEU Summary\n")
        f.write("=" * 70 + "\n")
        for path, bleu in results:
            f.write(f"{os.path.basename(path):45s} BLEU = {bleu * 100:.2f}\n")

    print(f"\n✅ 所有最终结果与翻译样例已保存到: {save_path}")


if __name__ == "__main__":
    evaluate_from_checkpoints()
