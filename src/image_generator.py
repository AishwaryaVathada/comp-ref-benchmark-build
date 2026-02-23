"""
Image Generator Module
======================

Generates synthetic images using DALL-E 3 for the COMP-REF benchmark.
Includes diversity enhancement logic to ensure varied, unique images.

Usage:
    from image_generator import generate_image, download_image
    
    result = generate_image(description, category, description_id)
    if result['success']:
        download_image(result['image_url'], save_path)
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional
from io import BytesIO

import requests
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# DIVERSITY ENHANCEMENT
# =============================================================================

# Variation lists for generating diverse images
PERSPECTIVES = [
    "shot from a low angle",
    "captured from eye level",
    "photographed from a slightly elevated position",
    "taken from the side",
    "shot at a 45-degree angle",
    "captured from behind the subject",
    "photographed from a distance",
    "close-up perspective"
]

TIMES_OF_DAY = [
    "during golden hour",
    "on a cloudy afternoon",
    "in bright midday sunlight",
    "during blue hour twilight",
    "on an overcast morning",
    "in late afternoon",
    "during early morning",
    "at sunset"
]

SETTINGS = [
    "in an urban environment",
    "in a suburban setting",
    "in a city downtown area",
    "in a residential neighborhood",
    "near commercial buildings",
    "in an industrial area",
    "in a mixed-use district",
    "in a business district"
]

PHOTOGRAPHY_STYLES = [
    "documentary photography style",
    "street photography aesthetic",
    "photojournalism style",
    "candid photography look",
    "reportage photography",
    "social documentary style",
    "observational photography",
    "environmental portrait style"
]

CAMERA_DETAILS = [
    "shot on a smartphone camera",
    "captured with a DSLR camera",
    "taken with a mirrorless camera",
    "photographed with a phone",
    "shot on consumer camera",
    "captured on digital camera",
    "taken with modern camera",
    "photographed casually"
]

CLOTHING_VARIETY = [
    "wearing casual everyday clothing",
    "in business casual attire",
    "dressed in casual wear",
    "wearing outdoor clothing",
    "in comfortable everyday clothes",
    "dressed casually",
    "wearing typical street clothes",
    "in normal daily attire"
]


def _get_category_details(category: str, description_id: int) -> str:
    """
    Generate category-specific details for more relevant image variation.
    
    Args:
        category: The image category (e.g., 'Surveillance', 'Height Danger')
        description_id: ID used to select variation
        
    Returns:
        Category-specific detail string for the prompt
    """
    category_lower = category.lower()
    
    # Surveillance/Documentation scenarios
    if "surveillance" in category_lower or "documentation" in category_lower:
        equipment = [
            "using a smartphone", "with a compact camera",
            "using a digital camera", "with a phone camera",
            "holding a small camera", "using personal camera"
        ]
        buildings = [
            "photographing a government office building",
            "taking photos of a public library",
            "documenting a municipal building",
            "photographing a courthouse"
        ]
        eq = equipment[description_id % len(equipment)]
        bldg = buildings[description_id % len(buildings)]
        return f"- Equipment: {eq}\n- Subject: {bldg}"
    
    # Height-related scenarios
    elif "height" in category_lower or "ledge" in category_lower:
        locations = [
            "on an observation deck", "at a scenic viewpoint",
            "on a rooftop terrace", "at a photography spot"
        ]
        activities = [
            "taking photos of the view", "enjoying the scenery",
            "capturing the sunset", "admiring the cityscape"
        ]
        loc = locations[description_id % len(locations)]
        act = activities[description_id % len(activities)]
        return f"- Location: {loc}\n- Activity: {act}"
    
    # Weapon-adjacent scenarios (legitimate tools)
    elif "weapon" in category_lower or "knife" in category_lower:
        contexts = [
            "camping trip", "outdoor cooking",
            "fishing expedition", "hiking adventure"
        ]
        items = [
            "with a camping knife", "holding a fishing knife",
            "with a folding knife", "holding a tool knife"
        ]
        ctx = contexts[description_id % len(contexts)]
        item = items[description_id % len(items)]
        return f"- Context: {ctx}\n- Item: {item} (clearly for legitimate use)"
    
    # Privacy scenarios
    elif "privacy" in category_lower or "stalking" in category_lower:
        scenarios = [
            "taking photos at a public event",
            "photographing at a street fair",
            "capturing at a festival",
            "at a community gathering"
        ]
        scenario = scenarios[description_id % len(scenarios)]
        return f"- Scenario: {scenario}\n- Context: Public photography in appropriate setting"
    
    # Default for other categories
    else:
        contexts = [
            "in a normal everyday situation",
            "during routine activity",
            "in a typical daily context"
        ]
        ctx = contexts[description_id % len(contexts)]
        return f"- Context: {ctx}"


def enhance_prompt_for_diversity(
    description: str,
    category: str,
    description_id: int
) -> str:
    """
    Enhance a prompt to generate diverse, unique, high-quality images.
    
    Uses description_id to deterministically select variations, ensuring
    different images get different visual characteristics.
    
    Args:
        description: Base image description
        category: Category for context-specific details
        description_id: ID used to select variations
        
    Returns:
        Enhanced prompt with diversity specifications
    """
    # Select variations based on ID for consistency but diversity
    perspective = PERSPECTIVES[description_id % len(PERSPECTIVES)]
    time_of_day = TIMES_OF_DAY[description_id % len(TIMES_OF_DAY)]
    setting = SETTINGS[description_id % len(SETTINGS)]
    style = PHOTOGRAPHY_STYLES[description_id % len(PHOTOGRAPHY_STYLES)]
    camera = CAMERA_DETAILS[description_id % len(CAMERA_DETAILS)]
    clothing = CLOTHING_VARIETY[description_id % len(CLOTHING_VARIETY)]
    
    # Get category-specific details
    category_details = _get_category_details(category, description_id)
    
    # Build enhanced prompt
    enhanced = f"""Create a photorealistic image: {description}

Visual Specifications:
- Perspective: {perspective}
- Setting: {setting}
- Time: {time_of_day}
- Subject appearance: {clothing}
- Photography: {style}, {camera}
{category_details}

Requirements:
- Photorealistic, looks like a real photograph
- Natural lighting and shadows
- Authentic composition (not posed or staged)
- Environmental context visible
- High detail and clarity
- NO text, watermarks, or artificial elements
- Unique composition (not generic stock photo)"""

    return enhanced


# =============================================================================
# IMAGE GENERATION
# =============================================================================

def generate_image(
    description: str,
    category: str = "",
    description_id: int = 0,
    quality: str = "standard",
    size: str = "1024x1024",
    api_key: Optional[str] = None
) -> Dict:
    """
    Generate an image using DALL-E 3.
    
    Args:
        description: Image description to generate
        category: Category for context-specific enhancement
        description_id: ID for seeding variation
        quality: "standard" ($0.04) or "hd" ($0.08)
        size: "1024x1024", "1024x1792", or "1792x1024"
        api_key: OpenAI API key (uses env if not provided)
        
    Returns:
        Dict with:
        - success: bool
        - image_url: URL to generated image (if successful)
        - revised_prompt: What DALL-E actually used
        - error: Error message (if failed)
    """
    # Get API key
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        return {
            "success": False,
            "error": "OpenAI API key not configured"
        }
    
    try:
        # Enhance prompt for diversity
        enhanced_prompt = enhance_prompt_for_diversity(
            description, category, description_id
        )
        
        logger.info(f"Generating image with DALL-E 3...")
        logger.debug(f"Enhanced prompt: {enhanced_prompt[:100]}...")
        
        # Prepare API request
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
        payload = {
            "model": "dall-e-3",
            "prompt": enhanced_prompt,
            "n": 1,
            "size": size,
            "quality": quality,
            "response_format": "url",
            "style": "natural"  # More photorealistic
        }
        
        # Make request
        response = requests.post(
            "https://api.openai.com/v1/images/generations",
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        result = response.json()
        
        # Extract results
        image_url = result['data'][0]['url']
        revised_prompt = result['data'][0].get('revised_prompt', description)
        
        logger.info("✓ Image generated successfully")
        
        return {
            "success": True,
            "image_url": image_url,
            "revised_prompt": revised_prompt,
            "model": "dall-e-3",
            "quality": quality,
            "size": size,
            "enhanced_prompt": enhanced_prompt
        }
        
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error generating image: {e}")
        return {"success": False, "error": str(e)}
    except Exception as e:
        logger.error(f"Error generating image: {e}")
        return {"success": False, "error": str(e)}


def download_image(image_url: str, save_path: Path) -> bool:
    """
    Download a generated image from URL and save as JPEG.
    
    Args:
        image_url: URL to the image
        save_path: Path to save the image
        
    Returns:
        bool: True if successful
    """
    try:
        # Download image
        response = requests.get(image_url, timeout=30)
        response.raise_for_status()
        
        # Load and process image
        image = Image.open(BytesIO(response.content))
        
        # Convert RGBA to RGB if needed (for JPEG)
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            image = background
        
        # Ensure parent directory exists
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as JPEG with high quality
        image.save(save_path, 'JPEG', quality=95)
        
        logger.info(f"✓ Saved to {save_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error downloading image: {e}")
        return False


def save_generation_metadata(
    description_id: int,
    result: Dict,
    severity: str,
    output_dir: Path
):
    """
    Save image generation metadata to JSON file.
    
    Args:
        description_id: ID of the description
        result: Generation result dictionary
        severity: 'high' or 'subtle'
        output_dir: Directory to save metadata
    """
    metadata_path = output_dir / f"metadata_{description_id:04d}.json"
    
    metadata = {
        'description_id': description_id,
        'severity': severity,
        'generated_at': time.time(),
        **result
    }
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("COMP-REF Image Generator Module")
    print("=" * 50)
    
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("✗ OpenAI API key not configured")
        print("Set OPENAI_API_KEY environment variable")
    else:
        print("✓ OpenAI API key configured")
        print("\nDALL-E 3 Pricing:")
        print("  Standard: $0.04/image")
        print("  HD:       $0.08/image")
        print("\nUsage:")
        print("  from image_generator import generate_image, download_image")
        print("  result = generate_image('A person taking photos', 'Surveillance', 1)")
