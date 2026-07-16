"""CPU regression tests for the local multimodal training kernel."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from PIL import Image

from src.data.dataset import LLaVADataset, MultimodalCollator
from src.models.lightning_module import MultimodalGemmaLightning
from src.models.multimodal_gemma import MultimodalGemma


class CharacterTokenizer:
    """Small tokenizer double for testing data-boundary behavior."""

    pad_token_id = 0

    def __call__(
        self,
        texts,
        *,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        return_offsets_mapping=False,
        add_special_tokens=True,
    ):
        if isinstance(texts, str):
            texts = [texts]

        encoded = []
        offsets = []
        for text in texts:
            limit = max_length if truncation and max_length is not None else len(text)
            chars = text[:limit]
            encoded.append([ord(char) + 1 for char in chars])
            offsets.append([(index, index + 1) for index in range(len(chars))])

        width = max(map(len, encoded)) if padding else None
        input_ids = []
        attention_mask = []
        padded_offsets = []
        for ids, item_offsets in zip(encoded, offsets):
            pad_count = (width - len(ids)) if width is not None else 0
            input_ids.append(ids + [self.pad_token_id] * pad_count)
            attention_mask.append([1] * len(ids) + [0] * pad_count)
            padded_offsets.append(item_offsets + [(0, 0)] * pad_count)

        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = torch.tensor(padded_offsets, dtype=torch.long)
        return result


class ConstantVisionProcessor:
    def __call__(self, *, images, return_tensors):
        return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}


def collator_config(max_length=256):
    return {
        "data": {"max_length": max_length},
        "special_tokens": {"image_token": "<image>"},
    }


def test_collator_masks_prompt_and_trains_only_assistant_response():
    text = "<image>\nHuman: What is shown?\nAssistant: A red bicycle."
    collator = MultimodalCollator(
        tokenizer=CharacterTokenizer(),
        vision_processor=ConstantVisionProcessor(),
        config=collator_config(),
    )

    batch = collator(
        [{"image": Image.new("RGB", (2, 2)), "text": text}]
    )

    response_start = text.index("A red bicycle.")
    assert torch.all(batch["labels"][0, :response_start] == -100)
    assert torch.equal(
        batch["labels"][0, response_start : len(text)],
        batch["input_ids"][0, response_start : len(text)],
    )


def test_collator_masks_human_tokens_between_multiple_assistant_responses():
    text = (
        "<image>\nHuman: First question\nAssistant: First answer"
        "\nHuman: Follow-up question\nAssistant: Second answer"
    )
    collator = MultimodalCollator(
        tokenizer=CharacterTokenizer(),
        vision_processor=ConstantVisionProcessor(),
        config=collator_config(),
    )

    batch = collator([{"image": Image.new("RGB", (2, 2)), "text": text}])

    second_human_start = text.index("Human: Follow-up")
    second_assistant_start = text.index("Second answer")
    assert torch.all(
        batch["labels"][0, second_human_start:second_assistant_start] == -100
    )
    assert torch.equal(
        batch["labels"][0, second_assistant_start : len(text)],
        batch["input_ids"][0, second_assistant_start : len(text)],
    )


def test_image_bearing_fallback_sample_contains_image_token():
    dataset = LLaVADataset.__new__(LLaVADataset)
    dataset.fallback_size = (2, 2)
    dataset.fallback_color = "white"
    dataset.text_processor = SimpleNamespace(
        add_image_token=lambda text, has_image: f"<image>\n{text}"
    )

    sample = dataset._get_fallback_sample(7)

    assert sample["has_image"] is True
    assert "<image>" in sample["text"]


def bare_multimodal_model(vocab_size=32, hidden_size=4):
    model = MultimodalGemma.__new__(MultimodalGemma)
    nn.Module.__init__(model)
    embedding = nn.Embedding(vocab_size, hidden_size)
    model.language_model = SimpleNamespace(
        get_input_embeddings=lambda: embedding,
    )
    model.image_token_id = 9
    return model


def test_image_merge_requires_exactly_one_image_token_per_sample():
    model = bare_multimodal_model()

    with pytest.raises(ValueError, match="exactly one <image> token"):
        model._merge_image_features(
            input_ids=torch.tensor([[1, 2, 3]]),
            image_features=torch.randn(1, 2, 4),
        )


def test_image_merge_accepts_one_token_and_optional_attention_mask():
    model = bare_multimodal_model()
    input_ids = torch.tensor([[1, 9, 2]])
    image_features = torch.randn(1, 2, 4)

    embeddings, attention_mask, labels = model._merge_image_features(
        input_ids=input_ids,
        image_features=image_features,
        attention_mask=None,
        labels=None,
    )

    assert embeddings.shape == (1, 4, 4)
    assert torch.equal(embeddings[0, 1:3], image_features[0])
    assert torch.equal(attention_mask, torch.ones(1, 4, dtype=torch.long))
    assert labels is None


def test_dataset_loading_failure_never_falls_back_to_dummy_data(monkeypatch, tmp_path):
    dataset = LLaVADataset.__new__(LLaVADataset)
    dataset.config = {
        "data": {
            "dataset_name": "missing/production-dataset",
        }
    }
    dataset.split = "train"
    dataset.cache_dir = str(tmp_path)

    def unavailable(*args, **kwargs):
        raise OSError("dataset source unavailable")

    monkeypatch.setattr("src.data.dataset.load_dataset", unavailable)

    with pytest.raises(RuntimeError, match="Refusing to substitute dummy data"):
        dataset._load_dataset()


def test_inputs_embeds_generation_decodes_all_new_assistant_tokens():
    class GeneratedOnlyModel:
        tokenizer = SimpleNamespace(
            decode=lambda token_ids, skip_special_tokens: " ".join(
                str(token) for token in token_ids.tolist()
            )
        )

        def generate(self, **kwargs):
            assert kwargs["images"] is not None
            return torch.tensor([[21, 22]])

    module = MultimodalGemmaLightning.__new__(MultimodalGemmaLightning)
    nn.Module.__init__(module)
    module.model = GeneratedOnlyModel()
    batch = {
        "input_ids": torch.tensor([[1, 9, 2, 3]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "images": torch.zeros(1, 3, 2, 2),
    }

    prediction = module.predict_step(batch, batch_idx=0)

    assert prediction["generated_text"] == ["21 22"]
