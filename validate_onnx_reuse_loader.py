import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from smart_sar_atr.data import create_dataloaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="ONNX model path")
    parser.add_argument("--train-dir", type=str, required=True, help="Train split path (for class discovery / same pipeline)")
    parser.add_argument("--test-dir", type=str, required=True, help="Test split path")
    parser.add_argument("--val-dir", type=str, default=None, help="Optional val split path")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--mean", type=float, default=0.5)
    parser.add_argument("--std", type=float, default=0.5)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--providers", nargs="+", default=["CPUExecutionProvider"])
    args = parser.parse_args()

    # 关键：直接复用训练工程的数据构造逻辑
    data = create_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        image_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mean=args.mean,
        std=args.std,
        val_split=args.val_split,
        seed=args.seed,
    )

    if data.test is None:
        raise ValueError("No test loader found. Please provide --test-dir.")

    class_names = data.class_names
    num_classes = len(class_names)

    sess = ort.InferenceSession(args.model, providers=args.providers)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_class_total = np.zeros(num_classes, dtype=np.int64)
    per_class_correct = np.zeros(num_classes, dtype=np.int64)

    total = 0
    correct = 0

    for batch in data.test:
        # 兼容常见 dataloader 返回形式
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            images, targets = batch[0], batch[1]
        else:
            raise TypeError(f"Unexpected batch type: {type(batch)}")

        # torch tensor -> numpy
        x = images.detach().cpu().numpy().astype(np.float32)
        y = targets.detach().cpu().numpy().astype(np.int64)

        logits = sess.run([output_name], {input_name: x})[0]
        preds = np.argmax(logits, axis=1)

        total += y.shape[0]
        correct += int((preds == y).sum())

        for t, p in zip(y, preds):
            confusion[t, p] += 1
            per_class_total[t] += 1
            if t == p:
                per_class_correct[t] += 1

    accuracy = correct / total if total > 0 else 0.0
    per_class_accuracy = {
        class_names[i]: (float(per_class_correct[i] / per_class_total[i]) if per_class_total[i] > 0 else 0.0)
        for i in range(num_classes)
    }

    result = {
        "model": args.model,
        "num_samples": int(total),
        "num_classes": num_classes,
        "class_names": class_names,
        "correct": int(correct),
        "accuracy": float(accuracy),
        "accuracy_percent": float(accuracy * 100.0),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion.tolist(),
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output_json is not None:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] saved to: {out_path}")


if __name__ == "__main__":
    main()
