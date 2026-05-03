from __future__ import annotations

import argparse
import json

from app.inference import URLClassifierService


def main() -> int:
    parser = argparse.ArgumentParser(description="Предсказание класса URL по строке ссылки")
    parser.add_argument("--url", required=True, help="URL или домен для проверки")
    parser.add_argument("--model-path", default="models/url_semantic_cnn.pt", help="Путь до .pt модели")
    args = parser.parse_args()

    service = URLClassifierService(args.model_path)
    result = service.predict(args.url)

    print(json.dumps(
        {
            "url": args.url,
            "predicted_label": result.label,
            "confidence": round(result.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in result.probabilities.items()},
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
