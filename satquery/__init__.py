"""satquery: satellite-image question answering with one small VLM and one LoRA adapter per task."""

TASKS: tuple[str, ...] = ("vqa", "grounding", "change_vqa", "fusion")
