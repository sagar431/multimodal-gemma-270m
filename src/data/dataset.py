"""
Dataset implementation for LLaVA multimodal training
"""
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
import requests
from PIL import Image
import io
from typing import Dict, Any, List, Optional, Union
import logging
import time
from pathlib import Path

from .processors import ImageProcessor, TextProcessor

logger = logging.getLogger(__name__)


class LLaVADataset(Dataset):
    """LLaVA dataset for multimodal training"""
    
    def __init__(
        self,
        config: Dict[str, Any],
        split: str = "train",
        transform: Optional[Any] = None
    ):
        self.config = config
        self.split = split
        self.transform = transform
        
        # Initialize processors
        self.image_processor = ImageProcessor(config)
        self.text_processor = TextProcessor(config)
        
        # Dataset configuration
        data_config = config["data"]
        self.cache_dir = data_config.get("cache_dir", "./data/cache")
        self.image_size = data_config["image_size"]
        
        # COCO configuration
        coco_config = config.get("coco", {})
        self.coco_base_url = coco_config.get("base_url", "http://images.cocodataset.org/train2017/")
        self.download_timeout = coco_config.get("download_timeout", 30)
        self.retry_attempts = coco_config.get("retry_attempts", 3)
        self.fallback_size = tuple(coco_config.get("fallback_image_size", [224, 224]))
        self.fallback_color = coco_config.get("fallback_image_color", "white")
        
        # Load dataset (with caching of processed data)
        self._load_dataset_with_cache()

        # Statistics
        self.successful_images = 0
        self.failed_images = 0

        logger.info(f"Initialized LLaVADataset with {len(self.dataset)} samples for split '{split}'")
    
    def _load_dataset_with_cache(self):
        """Load dataset with caching of processed/filtered data"""
        data_config = self.config["data"]

        # Generate cache key based on processing parameters
        use_subset = data_config.get("use_subset", False)
        subset_size = data_config.get("subset_size", 10000) if use_subset else "full"
        filter_long = data_config.get("filter_long_conversations", True)
        max_turns = data_config.get("max_conversation_turns", 6)

        cache_key = f"processed_{subset_size}_filter{filter_long}_turns{max_turns}"
        processed_cache_path = Path(self.cache_dir) / f"{cache_key}"

        # Try to load from processed cache
        if processed_cache_path.exists():
            try:
                from datasets import load_from_disk
                self.dataset = load_from_disk(str(processed_cache_path))
                logger.info(f"✅ Loaded cached processed dataset from {processed_cache_path}")
                logger.info(f"   Dataset size: {len(self.dataset)} samples (no re-processing needed!)")
                return
            except Exception as e:
                logger.warning(f"Failed to load cached dataset: {e}, will reprocess...")

        # Load and process dataset
        logger.info("Processing dataset (will be cached for future runs)...")
        self._load_dataset()

        # Apply subset
        if use_subset:
            actual_subset = min(data_config.get("subset_size", 10000), len(self.dataset))
            self.dataset = self.dataset.select(range(actual_subset))
            logger.info(f"Applied subset: {actual_subset} samples")

        # Apply filtering
        if filter_long:
            self._filter_dataset()

        # Save processed dataset to cache
        try:
            processed_cache_path.mkdir(parents=True, exist_ok=True)
            self.dataset.save_to_disk(str(processed_cache_path))
            logger.info(f"✅ Saved processed dataset to cache: {processed_cache_path}")
            logger.info(f"   Future runs will load instantly!")
        except Exception as e:
            logger.warning(f"Failed to cache processed dataset: {e}")

    def _load_dataset(self):
        """Load the LLaVA dataset from HuggingFace"""
        dataset_name = self.config["data"]["dataset_name"]

        # Create cache directory
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

        # Try different loading approaches
        loading_strategies = [
            # Strategy 1: Simple loading without problematic parameters
            lambda: load_dataset(
                dataset_name,
                split=self.split,
                cache_dir=self.cache_dir
            ),

            # Strategy 2: With streaming disabled
            lambda: load_dataset(
                dataset_name,
                split=self.split,
                cache_dir=self.cache_dir,
                streaming=False
            ),

            # Strategy 3: Different data format approach
            lambda: self._load_alternative_format(dataset_name),

            # Strategy 4: Load from local files if available
            lambda: self._load_local_dataset(dataset_name)
        ]

        failures = []
        for i, strategy in enumerate(loading_strategies):
            try:
                logger.info(f"Trying dataset loading strategy {i+1}...")
                self.dataset = strategy()

                # Validate dataset
                if len(self.dataset) == 0:
                    raise ValueError("Dataset is empty")

                logger.info(f"Successfully loaded {len(self.dataset)} examples from {dataset_name}")
                return

            except Exception as e:
                logger.warning(f"Strategy {i+1} failed: {e}")
                failures.append(f"strategy {i + 1}: {e}")

        details = "; ".join(failures)
        raise RuntimeError(
            f"Failed to load production dataset '{dataset_name}'. "
            "Refusing to substitute dummy data. "
            f"Loader failures: {details}"
        )

    def _load_alternative_format(self, dataset_name):
        """Try alternative loading format for LLaVA dataset"""
        try:
            # Try loading with explicit JSON format
            from datasets import load_dataset, DownloadConfig

            download_config = DownloadConfig(
                resume_download=True,
                force_download=False,
                use_etag=False
            )

            return load_dataset(
                "json",
                data_files={
                    "train": "hf://datasets/liuhaotian/LLaVA-Instruct-150K/llava_instruct_150k.json"
                },
                split=self.split,
                cache_dir=self.cache_dir,
                download_config=download_config
            )
        except Exception as e:
            logger.warning(f"Alternative format loading failed: {e}")
            raise

    def _load_local_dataset(self, dataset_name):
        """Try to load dataset from local files or alternative sources"""
        return load_dataset(
            dataset_name,
            split=self.split,
            cache_dir=self.cache_dir
        )

    def _create_dummy_dataset(self):
        """Create a small dummy dataset for testing"""
        from datasets import Dataset

        dummy_data = []
        for i in range(100):  # Small dataset for testing
            # Use realistic COCO-style filenames that will trigger fallback
            coco_filename = f"{str(i).zfill(12)}.jpg"
            dummy_data.append({
                "id": str(i),
                "image": coco_filename,
                "conversations": [
                    {
                        "from": "human",
                        "value": f"What do you see in image {i}?"
                    },
                    {
                        "from": "gpt",
                        "value": f"I can see an image numbered {i}."
                    }
                ]
            })

        return Dataset.from_list(dummy_data)

    def _create_development_dataset(self):
        """Create a larger dummy dataset for development/testing"""
        from datasets import Dataset
        import random

        # Create more realistic sample data for development
        dummy_data = []

        # Common visual questions and responses
        questions = [
            "What do you see in this image?",
            "Describe the main objects in the picture.",
            "What is the person doing?",
            "What colors are prominent in this image?",
            "Can you identify any animals in the picture?",
            "What's the setting or location of this image?",
            "Are there any vehicles visible?",
            "What's the weather like in the image?",
            "How many people are in the picture?",
            "What objects are on the table?",
        ]

        responses = [
            "I can see a person standing in a park with trees in the background.",
            "The image shows a cat sitting on a windowsill, looking outside.",
            "There's a red car parked on a street with buildings nearby.",
            "I notice several people walking on a busy sidewalk.",
            "The picture contains a bowl of fruit on a wooden table.",
            "I can see a dog playing in a grassy field.",
            "The image shows a bicycle leaning against a wall.",
            "There's a group of children playing in a playground.",
            "I can see mountains in the distance with a clear blue sky.",
            "The picture shows a kitchen with modern appliances.",
        ]

        # Generate realistic sample size for development
        num_samples = self.config["data"].get("subset_size", 10000) if self.config["data"].get("use_subset", False) else 50000

        for i in range(num_samples):
            # Use realistic COCO-style filenames
            coco_filename = f"{str(i % 1000).zfill(12)}.jpg"
            question = random.choice(questions)
            response = random.choice(responses)

            dummy_data.append({
                "id": str(i),
                "image": coco_filename,
                "conversations": [
                    {
                        "from": "human",
                        "value": question
                    },
                    {
                        "from": "gpt",
                        "value": response
                    }
                ]
            })

        logger.info(f"Created development dataset with {len(dummy_data)} samples")
        return Dataset.from_list(dummy_data)

    def _filter_dataset(self):
        """Filter dataset for faster training"""
        logger.info("Applying speed optimization filters...")

        filtering_config = self.config["data"]["filtering"]
        data_config = self.config["data"]

        original_size = len(self.dataset)
        filtered_indices = []

        # Use all indices (subset already applied in __init__ if enabled)
        indices = list(range(original_size))

        max_turns = data_config.get("max_conversation_turns", 6)
        max_tokens = filtering_config.get("max_tokens_per_sample", 256)
        max_length = filtering_config.get("max_length", 800)

        for idx in indices:
            try:
                item = self.dataset[idx]
                conversations = item.get("conversations", [])

                # Filter by conversation length
                if len(conversations) > max_turns:
                    continue

                # Estimate token count (rough approximation: 1 token ≈ 4 chars)
                total_text = ""
                for conv in conversations:
                    total_text += conv.get("value", "")

                estimated_tokens = len(total_text) // 4
                if estimated_tokens > max_tokens:
                    continue

                # Check if it's image-related (has visual keywords)
                has_visual_content = any(
                    keyword in total_text.lower()
                    for keyword in ["see", "image", "picture", "photo", "visual", "look", "show", "appear", "visible"]
                )

                if filtering_config.get("min_image_questions", 1) > 0 and not has_visual_content:
                    continue

                # Check final text length
                if len(total_text) > max_length:
                    continue

                filtered_indices.append(idx)

            except Exception as e:
                logger.debug(f"Error filtering item {idx}: {e}")
                continue

        # Apply filtering
        if filtered_indices:
            self.dataset = self.dataset.select(filtered_indices)

        filtered_size = len(self.dataset)
        reduction_pct = (1 - filtered_size / original_size) * 100

        logger.info(f"Dataset filtered: {original_size:,} → {filtered_size:,} samples")
        logger.info(f"Reduction: {reduction_pct:.1f}% (faster training!)")

        return self.dataset
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample from the dataset with improved error handling"""
        try:
            item = self.dataset[idx]

            # Load and process image
            image = self._load_image(item.get("image", ""))

            # Process conversation text with robust handling
            conversations = item.get("conversations", [])
            if not conversations or not isinstance(conversations, list):
                # Fallback if no valid conversations
                conversations = [
                    {"from": "human", "value": "What do you see in this image?"},
                    {"from": "gpt", "value": "I can see an image that contains various visual elements."}
                ]

            formatted_text = self.text_processor.format_conversation(conversations)

            # Add image token if image is present
            formatted_text = self.text_processor.add_image_token(formatted_text, image is not None)

            # More lenient validation - only reject if truly problematic
            if not self.text_processor.validate_text(formatted_text):
                # Create a better fallback based on original conversations
                try:
                    # Try to extract any usable content
                    fallback_content = "What do you see in this image?"
                    if conversations and len(conversations) > 0:
                        first_conv = conversations[0]
                        if isinstance(first_conv, dict) and "value" in first_conv:
                            user_text = str(first_conv["value"]).strip()
                            if user_text and len(user_text) > 5:
                                fallback_content = user_text

                    formatted_text = f"<image>\nHuman: {fallback_content}\nAssistant: I can see an image."
                except Exception:
                    formatted_text = "<image>\nHuman: What do you see?\nAssistant: I see an image."

            return {
                "image": image,
                "text": formatted_text,
                "conversations": conversations,
                "id": item.get("id", f"sample_{idx}"),
                "image_filename": item.get("image", ""),
                "has_image": image is not None
            }

        except Exception as e:
            logger.debug(f"Error processing item {idx}: {e}")
            # Return a fallback sample (reduce logging level to debug)
            return self._get_fallback_sample(idx)
    
    def _load_image(self, image_filename: str) -> Optional[Image.Image]:
        """Load image from COCO dataset with retry logic"""
        if not image_filename or not image_filename.strip():
            return None

        # Check if it's a dummy image (contains "dummy_")
        if "dummy_" in image_filename:
            logger.debug(f"Using placeholder image for {image_filename}")
            return self._create_fallback_image()

        # For actual dummy filenames from our generated dataset (short numbers), use placeholder
        filename_without_ext = image_filename.replace('.jpg', '').replace('.png', '')
        if image_filename and filename_without_ext.isdigit() and len(filename_without_ext) <= 6:
            logger.debug(f"Using placeholder image for dummy filename: {image_filename}")
            return self._create_fallback_image()

        # Check cache first
        cache_path = Path(self.cache_dir) / "images" / image_filename
        if cache_path.exists():
            try:
                image = Image.open(cache_path).convert('RGB')
                self.successful_images += 1
                return image
            except Exception:
                cache_path.unlink(missing_ok=True)  # Remove corrupted cache

        image_url = f"{self.coco_base_url}{image_filename}"

        for attempt in range(self.retry_attempts):
            try:
                response = requests.get(
                    image_url,
                    timeout=self.download_timeout,
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
                )
                response.raise_for_status()

                # Load and validate image
                image = Image.open(io.BytesIO(response.content)).convert('RGB')

                # Basic validation
                if image.size[0] < 10 or image.size[1] < 10:
                    raise ValueError("Image too small")

                # Cache the image
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(cache_path, "JPEG", quality=85)
                logger.debug(f"Cached image: {cache_path}")

                self.successful_images += 1
                return image

            except Exception as e:
                if attempt == self.retry_attempts - 1:
                    logger.debug(f"Failed to load image {image_filename} after {self.retry_attempts} attempts: {e}")
                    self.failed_images += 1
                    return self._create_fallback_image()
                else:
                    time.sleep(0.5)  # Brief pause before retry

        return self._create_fallback_image()
    
    def _create_fallback_image(self) -> Image.Image:
        """Create a fallback image when loading fails"""
        return Image.new('RGB', self.fallback_size, color=self.fallback_color)
    
    def _get_fallback_sample(self, idx: int) -> Dict[str, Any]:
        """Get a fallback sample when processing fails"""
        fallback_image = self._create_fallback_image()
        fallback_text = self.text_processor.add_image_token(
            "Human: What do you see in this image?\nAssistant: I can see a simple image.",
            has_image=True,
        )
        
        return {
            "image": fallback_image,
            "text": fallback_text,
            "conversations": [
                {"from": "human", "value": "What do you see in this image?"},
                {"from": "gpt", "value": "I can see a simple image."}
            ],
            "id": f"fallback_{idx}",
            "image_filename": "",
            "has_image": True
        }
    
    def get_stats(self) -> Dict[str, int]:
        """Get dataset statistics"""
        return {
            "total_samples": len(self),
            "successful_images": self.successful_images,
            "failed_images": self.failed_images,
            "success_rate": self.successful_images / (self.successful_images + self.failed_images) * 100 
                           if (self.successful_images + self.failed_images) > 0 else 0
        }


class MultimodalCollator:
    """Custom collator for multimodal data batching"""
    
    def __init__(
        self,
        tokenizer,
        vision_processor,
        config: Dict[str, Any],
        max_length: Optional[int] = None
    ):
        self.tokenizer = tokenizer
        self.vision_processor = vision_processor
        self.config = config
        self.max_length = max_length or config["data"]["max_length"]
        
        # Image token for processing
        self.image_token = config.get("special_tokens", {}).get("image_token", "<image>")
        conversation_config = config["data"].get("conversation", {})
        self.user_prefix = conversation_config.get("user_prefix", "Human: ")
        self.assistant_prefix = conversation_config.get(
            "assistant_prefix", "Assistant: "
        )
        self.turn_separator = conversation_config.get("turn_separator", "\n")

    def _assistant_response_spans(self, text: str) -> List[tuple[int, int]]:
        """Return character spans containing assistant content, excluding roles."""
        line_starts = [0]
        search_from = 0
        while self.turn_separator:
            separator_start = text.find(self.turn_separator, search_from)
            if separator_start < 0:
                break
            line_starts.append(separator_start + len(self.turn_separator))
            search_from = separator_start + len(self.turn_separator)

        turns = []
        for start in line_starts:
            if text.startswith(self.user_prefix, start):
                turns.append((start, "user", start + len(self.user_prefix)))
            elif text.startswith(self.assistant_prefix, start):
                turns.append(
                    (start, "assistant", start + len(self.assistant_prefix))
                )

        spans = []
        for index, (turn_start, role, content_start) in enumerate(turns):
            if role != "assistant":
                continue
            if index + 1 < len(turns):
                next_turn_start = turns[index + 1][0]
                content_end = max(
                    content_start, next_turn_start - len(self.turn_separator)
                )
            else:
                content_end = len(text)
            spans.append((content_start, content_end))
        return spans
        
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate a batch of samples"""
        
        images = []
        texts = []
        has_images = []
        
        for sample in batch:
            # Collect images
            if sample["image"] is not None:
                images.append(sample["image"])
                has_images.append(True)
            else:
                # Create placeholder image for samples without images
                placeholder = Image.new('RGB', (224, 224), color='white')
                images.append(placeholder)
                has_images.append(False)
            
            # Collect texts
            texts.append(sample["text"])
        
        # Process images using vision processor
        try:
            vision_inputs = self.vision_processor(
                images=images,
                return_tensors="pt"
            )
            pixel_values = vision_inputs["pixel_values"]
        except Exception as e:
            logger.error(f"Error processing images: {e}")
            # Create dummy pixel values
            pixel_values = torch.zeros(len(batch), 3, 224, 224)
        
        # Tokenize texts
        try:
            text_inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                return_offsets_mapping=True,
            )
        except Exception as e:
            logger.error(f"Error tokenizing texts: {e}")
            # Create dummy inputs
            text_inputs = {
                "input_ids": torch.zeros(len(batch), self.max_length, dtype=torch.long),
                "attention_mask": torch.ones(len(batch), self.max_length, dtype=torch.long)
            }
        
        offset_mapping = text_inputs.pop("offset_mapping", None)

        # Supervise assistant responses only. Prompt, role prefix, special tokens,
        # image token, and padding must never contribute to the language loss.
        labels = text_inputs["input_ids"].clone()
        labels.fill_(-100)
        if offset_mapping is not None:
            for row, (text, offsets) in enumerate(zip(texts, offset_mapping)):
                response_spans = self._assistant_response_spans(text)
                for column, (start, end) in enumerate(offsets.tolist()):
                    is_assistant_token = any(
                        start >= span_start and end <= span_end
                        for span_start, span_end in response_spans
                    )
                    if end > start and is_assistant_token:
                        labels[row, column] = text_inputs["input_ids"][row, column]

        labels[text_inputs["attention_mask"] == 0] = -100
        
        batch_dict = {
            "input_ids": text_inputs["input_ids"],
            "attention_mask": text_inputs["attention_mask"],
            "labels": labels,
            "images": pixel_values,
            "has_images": torch.tensor(has_images, dtype=torch.bool)
        }
        
        return batch_dict
