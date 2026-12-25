"""Small data-contract transforms for mixed SOAR training."""

from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MarkUnlabeled:
    """Attach the source role to PackDetInputs metadata."""

    def __init__(self, is_unlabeled: bool) -> None:
        self.is_unlabeled = is_unlabeled

    def transform(self, results: dict) -> dict:
        results['is_unlabeled'] = self.is_unlabeled
        return results

    def __call__(self, results: dict) -> dict:
        return self.transform(results)
