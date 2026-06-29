from dataclasses import asdict
from quality.quality_score import assess_quality
def generate_quality_report(image, threshold=0.62): return asdict(assess_quality(image, threshold))
