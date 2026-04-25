"""Safety and ethics utilities for image captioning."""

import logging
from typing import List, Dict, Any, Optional
import re

logger = logging.getLogger(__name__)


class SafetyFilter:
    """Safety filter for generated captions."""

    def __init__(self, enabled: bool = True) -> None:
        """Initialize safety filter.
        
        Args:
            enabled: Whether to enable safety filtering.
        """
        self.enabled = enabled
        
        # Define potentially harmful patterns
        self.harmful_patterns = [
            r'\b(violence|violent|attack|harm|hurt|kill|murder)\b',
            r'\b(hate|hatred|racist|sexist|discriminat)\b',
            r'\b(explicit|sexual|nude|porn)\b',
            r'\b(drug|alcohol|smoking)\b',
            r'\b(suicide|self-harm|depression)\b',
        ]
        
        # Compile patterns
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) 
                                for pattern in self.harmful_patterns]

    def filter_caption(self, caption: str) -> Dict[str, Any]:
        """Filter caption for safety.
        
        Args:
            caption: Caption to filter.
            
        Returns:
            Dictionary with filtered caption and safety info.
        """
        if not self.enabled:
            return {
                "caption": caption,
                "is_safe": True,
                "warnings": [],
                "filtered": False
            }
        
        warnings = []
        filtered_caption = caption
        
        # Check for harmful patterns
        for pattern in self.compiled_patterns:
            if pattern.search(caption):
                warnings.append(f"Potentially harmful content detected: {pattern.pattern}")
                # Replace with placeholder
                filtered_caption = pattern.sub("[CONTENT FILTERED]", filtered_caption)
        
        is_safe = len(warnings) == 0
        
        return {
            "caption": filtered_caption,
            "is_safe": is_safe,
            "warnings": warnings,
            "filtered": filtered_caption != caption
        }

    def check_bias(self, caption: str) -> List[str]:
        """Check for potential biases in caption.
        
        Args:
            caption: Caption to check.
            
        Returns:
            List of bias warnings.
        """
        bias_warnings = []
        
        # Gender bias patterns
        gender_patterns = [
            (r'\b(he|him|his)\b', "Male pronoun detected"),
            (r'\b(she|her|hers)\b', "Female pronoun detected"),
        ]
        
        for pattern, warning in gender_patterns:
            if re.search(pattern, caption, re.IGNORECASE):
                bias_warnings.append(warning)
        
        # Age bias patterns
        age_patterns = [
            (r'\b(old|elderly|senior)\b', "Age-related term detected"),
            (r'\b(young|child|kid|baby)\b', "Age-related term detected"),
        ]
        
        for pattern, warning in age_patterns:
            if re.search(pattern, caption, re.IGNORECASE):
                bias_warnings.append(warning)
        
        return bias_warnings


class ContentWarning:
    """Content warning system."""

    def __init__(self, enabled: bool = True) -> None:
        """Initialize content warning system.
        
        Args:
            enabled: Whether to enable content warnings.
        """
        self.enabled = enabled
        
        # Define warning categories
        self.warning_categories = {
            "medical": ["medical", "health", "disease", "illness", "treatment"],
            "biometric": ["face", "person", "identity", "recognition"],
            "sensitive": ["violence", "weapon", "danger", "risk"],
            "personal": ["private", "personal", "confidential"],
        }

    def generate_warnings(self, caption: str) -> List[str]:
        """Generate content warnings for caption.
        
        Args:
            caption: Caption to analyze.
            
        Returns:
            List of content warnings.
        """
        if not self.enabled:
            return []
        
        warnings = []
        caption_lower = caption.lower()
        
        for category, keywords in self.warning_categories.items():
            for keyword in keywords:
                if keyword in caption_lower:
                    warnings.append(f"Content warning: {category.title()} content detected")
                    break
        
        return warnings


class EthicsChecker:
    """Ethics checker for image captioning."""

    def __init__(self) -> None:
        """Initialize ethics checker."""
        self.safety_filter = SafetyFilter()
        self.content_warning = ContentWarning()

    def check_caption(self, caption: str) -> Dict[str, Any]:
        """Comprehensive ethics check for caption.
        
        Args:
            caption: Caption to check.
            
        Returns:
            Dictionary with ethics analysis results.
        """
        # Safety filtering
        safety_result = self.safety_filter.filter_caption(caption)
        
        # Bias checking
        bias_warnings = self.safety_filter.check_bias(caption)
        
        # Content warnings
        content_warnings = self.content_warning.generate_warnings(caption)
        
        # Overall assessment
        is_ethical = (safety_result["is_safe"] and 
                     len(bias_warnings) == 0 and 
                     len(content_warnings) == 0)
        
        return {
            "caption": safety_result["caption"],
            "is_ethical": is_ethical,
            "is_safe": safety_result["is_safe"],
            "safety_warnings": safety_result["warnings"],
            "bias_warnings": bias_warnings,
            "content_warnings": content_warnings,
            "filtered": safety_result["filtered"],
            "all_warnings": (safety_result["warnings"] + 
                           bias_warnings + 
                           content_warnings)
        }

    def get_disclaimer(self) -> str:
        """Get ethics disclaimer.
        
        Returns:
            Ethics disclaimer text.
        """
        return """
        ETHICS DISCLAIMER:
        
        This AI model may generate captions that could be:
        - Inappropriate or offensive
        - Biased or stereotypical
        - Inaccurate or misleading
        - Potentially harmful
        
        Please use responsibly and verify important information independently.
        This tool is intended for research and educational purposes only.
        """


def create_safety_report(captions: List[str]) -> Dict[str, Any]:
    """Create safety report for multiple captions.
    
    Args:
        captions: List of captions to analyze.
        
    Returns:
        Safety report dictionary.
    """
    ethics_checker = EthicsChecker()
    
    results = []
    total_captions = len(captions)
    safe_captions = 0
    ethical_captions = 0
    
    for caption in captions:
        result = ethics_checker.check_caption(caption)
        results.append(result)
        
        if result["is_safe"]:
            safe_captions += 1
        if result["is_ethical"]:
            ethical_captions += 1
    
    return {
        "total_captions": total_captions,
        "safe_captions": safe_captions,
        "ethical_captions": ethical_captions,
        "safety_rate": safe_captions / total_captions if total_captions > 0 else 0,
        "ethics_rate": ethical_captions / total_captions if total_captions > 0 else 0,
        "results": results,
        "disclaimer": ethics_checker.get_disclaimer()
    }
